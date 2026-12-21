<p align="center"><i>Qwen4-35B-A3B and Qwen3.8-Flash-Next on one RTX 3060 12 GB; the living model is closed (not delivered); the Qwen4 + DeepSeek donor hand-off is partly working, see docs/HANDOFF.md.</i></p>

<p align="center">We don't take on other hardware: we have only an NVIDIA card to test on, and only weekends, which go into new
ideas for running big models on small machines. You are free to fork this and make your own changes for your hardware;
pull requests are welcome.</p>

<p align="center">Watch this first: <a href="https://youtu.be/WSJL4SOIZDg?si=qPTa3jeK4YtDLCPy">NoPlaceLikeLocalhost</a></p>
<p align="center">For Inkling2mini: <a href="https://github.com/robertkarl/UnbiasedStrata">UnbiasedStrata</a></p>

<p align="center"><img src="docs/media/hotrod-hero.gif" width="380" alt="Strata Hot Rod: the Strata hexagon in fire and ice"></p>

<p align="center">This repo is for the hosters who like to get under the hood, tinker, tune and make things their own. Who believe in building, not just buying; in ingenuity over expensive hardware; and in pushing what they've got to do what others thought it couldn't.</p>

<p align="center">And in the spirit of open source, sharing what they build, learning from each other, and making the whole community better along the way.</p>

<p align="center">Take the machine you have. Make it your own. Share what you learn. See what it'll do.</p>

<h1 align="center">Strata-HotRod</h1>

<h2 align="center">111 GB of model. 30 GB of RAM. 12 GB of VRAM. Zero cloud.</h2>

<p align="center"><b>A 125-billion-parameter AI (Qwen3.8-Flash-Next) on one gaming card, streaming from your SSD.</b><br>
<b>The same engine runs Qwen4-35B-A3B, a 35-billion-parameter mixture-of-experts model: 140+ tokens/s with MTP drafts, at a 262K-token context.</b><br>
Nothing leaves your PC.</p>

<p align="center">
🔥 <b>hot experts</b> on the card &nbsp;→&nbsp; 🌡️ <b>warm</b> in RAM &nbsp;→&nbsp; ❄️ <b>cold</b> on the SSD
</p>

<p align="center">
  <img alt="Streams from SSD" src="https://img.shields.io/badge/STREAMS%20FROM-SSD-1c7ed6?style=for-the-badge">
  <img alt="30 GB RAM, up to 111 GB model" src="https://img.shields.io/badge/30%20GB%20RAM-111%20GB%20MODEL-d6336c?style=for-the-badge">
  <img alt="12 GB VRAM" src="https://img.shields.io/badge/12%20GB-VRAM-76b900?style=for-the-badge">
  <img alt="Qwen3.8-Flash-Next IQ3_S, 78 GB: 50-70 tokens/s (131K context)" src="https://img.shields.io/badge/QWEN3.8%20IQ3__S%2078%20GB-50--70%20TOK%2FS-e8590c?style=for-the-badge">
  <img alt="Qwen3.8-Flash-Next UD-Q4_K_XL, 111 GB: 15-25 tokens/s (14 Nov, learners still cold)" src="https://img.shields.io/badge/QWEN3.8%20Q4__K__XL%20111%20GB-15--22%20TOK%2FS-e8590c?style=for-the-badge">
  <img alt="UD-Q4_K_XL" src="https://img.shields.io/badge/UD--Q4__K__XL-Unsloth-555?style=for-the-badge">
  <img alt="262K context" src="https://img.shields.io/badge/262K-CONTEXT-0a7ea4?style=for-the-badge">
  <img alt="Qwen4-35B-A3B with MTP drafts: 140+ tokens/s (13 Dec, 262K context)" src="https://img.shields.io/badge/QWEN4%2035B--A3B-140%2B%20TOK%2FS-7048e8?style=for-the-badge">
</p>

<p align="center">
  <img alt="GPU: RTX 3060 12 GB" src="https://img.shields.io/badge/GPU-RTX%203060%2012%20GB-76b900?style=flat-square">
    <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-555?style=flat-square"></a>
</p>

<p align="center">
  <a href="#what-this-fork-adds">What it adds</a> ·
  <a href="#sequential-donor-hand-off-qwen-host-deepseek-donor">Donor hand-off</a> ·
  <a href="#how-fast">Speed</a> ·
  <a href="#what-you-see">The app</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#models">Models</a> ·
  <a href="#qwen4-35b-a3b">Qwen4</a> ·
  <a href="#install">Install</a> ·
  <a href="#where-this-came-from">Where from</a> ·
  <a href="#credits-and-license">Credits</a>
</p>

---

<table width="100%">
<tr>
<td align="center" width="33%"><h2>🚀 140+</h2>tokens/s for <a href="#qwen4-35b-a3b"><b>Qwen4-35B-A3B</b></a> with MTP drafts (13 Dec, 262K context; 110-138 over whole answers)</td>
<td align="center" width="33%"><h2>⚡ 1.5-1.9x</h2>the upstream Strata Qwen4-35B-A3B path on the same PC (104-131 tokens/s per request against about 68-70)</td>
<td align="center" width="33%"><h2>🧩 50-95</h2>tokens/s for <b>Qwen4-35B-A3B</b> on a simulated 16 GB RAM / 8 GB VRAM PC, tiered, with stand-ins</td>
</tr>
</table>

<table width="100%">
<tr>
<td align="center" width="33%"><h2>🧊 78 - 111 GB</h2>of model on a <b>30 GB</b> PC (IQ3_S and UD-Q4_K_XL), Qwen3.8-Flash-Next</td>
<td align="center" width="33%"><h2>🔥 50-70 / 15-25</h2>tokens/s on one RTX 3060, Qwen3.8-Flash-Next: IQ3_S (131K context, short answers) / UD-Q4_K_XL</td>
<td align="center" width="33%"><h2>⚡ 0.4 s</h2>to pick up a 45K-token conversation, Qwen3.8-Flash-Next (next turn, from the saved state)</td>
</tr>
</table>

<div align="justify">

A fork of [Strata](https://github.com/Niko1221/Strata) by Niko1221 and contributors (MIT). Strata keeps the experts in
RAM and reads from the SSD when RAM is short. This fork works on that path: it spreads the experts over the card, RAM and
the SSD and guesses ahead which ones to read. On Qwen4-35B-A3B (Unsloth UD-Q4_K_XL, 262K context) on one 12 GB card and
31 GB of RAM it runs at 140+ tokens/s with MTP drafts (110-138 over whole answers), about 1.5-1.9x upstream's own Qwen4
path on the same PC (13 Dec 2026).

For Qwen3.8-Flash-Next, Strata keeps Qwen's experts in
RAM and reads from the SSD when RAM is short; its docs call that path much slower. This fork works on that path: it
spreads the experts over the card, RAM and the SSD and guesses ahead which ones to read, so the 78 GB IQ3_S runs on 30 GB
of RAM at 50-70 tokens/s (131K context, short answers; the table below has the long prompts) further tested on their rig by [NoPlaceLikeLocalhost - (scorbo2) Benchmark](https://github.com/scorbo2/ai-playground/tree/master/benchmarking) , and Unsloth's 111 GB UD-Q4_K_XL
on the same PC at 15-25 tokens/s in short tests on 14 Nov (131K context, three questions, a 29K-token prompt read at 300-420
tokens/s; the learners were still cold, and it has not been measured as widely as IQ3_S).

</div>

> ### 🚀 Looking for Qwen4-35B-A3B? It is on this page.
> The same engine serves Qwen4-35B-A3B (Unsloth UD-Q4_K_XL, and the GSQ-RCO builds) beside Qwen3.8-Flash-Next. Its build, pack and
> run steps are in the [Qwen4-35B-A3B](#qwen4-35b-a3b) section, and the GSQ-RCO builds are in [GSQ-RCO builds](#gsq-rco-builds).

> ### Qwen3.8-Flash-Next and its figures are in this README.
> The Qwen3.8 sections are [Can Qwen3.8-Flash-Next run on an RTX 3060 12 GB with low RAM?](#can-qwen38-flash-next-run-on-an-rtx-3060-12-gb-with-low-ram), [How fast](#how-fast) (its tables), the Qwen3.8 Models row, and the Qwen3.8 steps in [Install](#install).

> ### 🐋 Looking for DeepSeek-V4.1-Flash? It is on another branch.
> **Go to the [`ds-v41` branch](https://github.com/sangharshadhyeta/Strata-HotRod/tree/ds-v41)**: it has its own engine
> (`strata-dsv41`), its own install steps and its own README, for the full model (IQ2_XXS, 7.5-8 tokens/s over a whole answer on this PC, peaking near 10) and
> the **Coder** (a half-expert coding version, about 9 tokens/s). `setup.py` is the Qwen3.8-Flash-Next installer; Qwen4 is built by hand (see below).
> The two branches are kept apart on purpose.

## Models

<div align="justify">

This engine (`strata`) runs Qwen3.8-Flash-Next and Qwen4-35B-A3B from the same code. Both are mixture-of-experts models; the
architecture (layers, experts, shapes) is read from the model file.

</div>

| Model | Files | Status | Measured |
|---|---|---|---|
| **Qwen3.8-Flash-Next** (125B) | IQ3_S (setup) or UD-Q4_K_XL | Set up by `setup.py`. Stand-ins, the learned look-ahead and its learners, the learned mask, MTP drafts, and loop passes (opt-in, off by default). | IQ3_S: 50-70 tokens/s at 131K context, short answers (24 Oct); UD-Q4_K_XL: 15-22 tokens/s (14 Nov, learners still cold). |
| **Qwen4-35B-A3B** (arch `qwen4exp`: 40 layers, 256 experts, top-8) | Unsloth UD-Q4_K_XL, 2 shards | First-class. Starts like any model. On: stand-ins and their learners, GPU look-ahead, MTP drafts with MTP slots, fused top-8 router, mode by fit (all in RAM when it fits, else tiered), RAM tier, adaptive swaps, route prior (opt-in), low-rank copies (opt-in), HC up-projection and multi-token stream kernels. Loop passes on Qwen4: own mode only (no file; a short GPU run on 16 Dec 2026 was correct and 25-35% slower); the trained adapter file is Qwen3.8's ([status](#qwen4-status)). | MTP drafts: 110-138 tok/s, up to 140; lookup drafts: 71-76 tok/s, 262K context (13 Dec). | 13 Dec 2026: 110-138 tok/s with the MTP draft head (140+ at peak), decode over whole answers as the engine reports it; 71-76 tok/s with lookup drafts. Short coding prompt, one request. |

Speed figures are for one RTX 3060-class 12 GB card, 31 GB RAM, NVMe, and a 262,144-token context unless noted.

## Qwen4-35B-A3B

<div align="justify">

Qwen4-35B-A3B runs on the same `strata` binary. It has 2048 hidden width, 40 trunk layers (10 attention, 30 GDN),
256 experts with top-8 routing, 4 hyper-connection streams and PLE. This section uses the Unsloth UD-Q4_K_XL GGUF; the GSQ-RCO builds are in [GSQ-RCO builds](#gsq-rco-builds).

**No gate.** Qwen4 starts like any model. A start-up shape check refuses only a model whose shape some compiled kernel
lacks. Old configs that still set `STRATA_QWEN4_EXPERIMENTAL` are accepted; the variable is ignored.

**Measured on 13 Dec 2026** (RTX 3060-class 12 GB, 31 GB RAM, NVMe, 262,144 context; prompts with exact answers - a
Fibonacci list, 2^40, an 80-number sum - each answer checked):

- with the MTP draft head (`--mtp <dir> --spec 4`): 110-138 tok/s over whole answers, 140+ at peaks (decode as the engine reports it);
- with lookup drafts (`--spec 4`, no `--mtp`): 71-76 tok/s;
- draft acceptance per reached position: 89-97% on the measured prompts;
- prompt read: a 351-token prompt in about 0.55 s (about 640 tokens/s);
- the VRAM expert cache serves 92-95% of routed experts; the rest come from RAM over PCIe or from the CPU.

The upstream Strata engine's own Qwen4 path ran at about 68 tok/s plain and about 70 with MTP drafts on the same PC
(262K context, per request including the prompt read). This engine runs 104-131 tok/s per request on that basis, about
1.5-1.9x. The upstream path is the baseline here; its authors' work is the starting point.

**Smaller PC (simulated: 16 GB RAM limit, about 8 GB of VRAM).** Qwen4 runs tiered by fit: hot experts in RAM, the rest read
from the SSD. 50-95 tok/s with stand-ins (ranks 3+), 20-30 tok/s without. On that setup stand-ins occasionally changed a
digit of a memorised sequence; with stand-ins off, answers were exact.

</div>

### Build the engine

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF \
  -DCMAKE_CUDA_ARCHITECTURES=86-real
cmake --build build --target strata -j
```

<div align="justify">

The binary is `build/strata` (`add_executable(strata ...)` in `CMakeLists.txt`; `EXE` in `setup.py`). `86-real` is the
RTX 30-series architecture; set your card's. CMake fetches the pinned ggml unless `-DSTRATA_GGML_DIR` names a checkout
(`CMakeLists.txt`, the `STRATA_GGML_DIR` option).

</div>

### Make the pack and the draft directory

The pack is the model's index and dense tensors. The routed experts are read from the GGUF in place. Run from the
checkout, with the Python that has `numpy` and the llama.cpp `gguf` package (`STRATA_GGUF_PY` can point to it):

```bash
.venv/bin/python tools/iq_pack.py --gguf <path-to-gguf>/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --out <qwen4-pack-dir>

.venv/bin/python tools/mtp_rt_any.py --layout qwen4 --gguf <path-to-mtp-gguf> --out <mtp-rt-dir>
```

<div align="justify">

- `--gguf` for `iq_pack.py` is shard 1; the other shard must sit beside it. The pack folder gets `index.txt`, `dense.bin`,
  `native_experts.txt`, and `tokenizer/` (the server reads the tokenizer from there).
- If the packer says a tensor needs `--compat-bf16`, add that flag and run again. It names the tensors
  (`tools/iq_pack.py`, the "needs --compat-bf16" messages).
- `mtp_rt_any.py --layout qwen4` takes Qwen4's MTP GGUF: `mtp-Qwen4-35B-A3B-Q8_0.gguf`, in the `MTP/` folder of the same
  Unsloth download as the model (also offered as Q6_K, Q5_K, Q4_K and BF16). `<mtp-rt-dir>` is the `--mtp` directory.

</div>

### Run it

Through the server (below) is the normal way. The engine itself reads `GEN` lines on stdin with `--serve`
(`serve/server.py`, the `StrataEngine` class), so a direct run is for checks only:

```bash
build/strata --serve --pack <qwen4-pack-dir> \
  --native <path-to-gguf>/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --expert-cache auto --prefill auto:4096 --max-context 262144 --kv int8 \
  --expert-profile <profile.bin> --mtp <mtp-rt-dir> --spec 4
```

<div align="justify">

- `--expert-cache auto` sizes the VRAM tier from the memory left after the weights (`generate.cpp`, `--expert-cache`).
- `--prefill auto:4096` caps the automatic prompt chunk at 4096 tokens (`generate.cpp`, the `auto:N` notes).
- `--kv int8` halves the KV cache's VRAM (`generate.cpp`, `--kv fp16|int8`). The default is `fp16`.
- `--expert-profile` takes the file the engine writes with `--expert-profile-save <file>` (the server key
  `expert_profile_save` does this). Not checked here: whether the engine starts when the file does not exist yet.

</div>

### Serve it with a config

`serve/server.py` starts `strata --serve` with the config's `exe` and `args` (`engine_args`, `engine_spawn_from_config`). Put the
engine options in `args` without `--serve`; the server adds it. Save this as `qwen4.json`:

```json
{
 "exe": "<path-to-checkout>/build/strata",
 "cwd": "<path-to-checkout>",
 "args": ["--pack", "<qwen4-pack-dir>",
          "--native", "<path-to-gguf>/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
          "--expert-cache", "auto", "--prefill", "auto:4096", "--max-context", "262144", "--kv", "int8",
          "--expert-profile", "<profile.bin>", "--mtp", "<mtp-rt-dir>", "--spec", "4"],
 "tokenizer": "<qwen4-pack-dir>/tokenizer",
 "model_name": "qwen4-35b-a3b"
}
```

```bash
python serve/server.py --engine strata --config qwen4.json --port 8080
```

<div align="justify">

- `model_name` is needed. Without it the server names the model after the file family, which is the Qwen3.8 name
  (`FAMILY_MODEL_NAMES` in `serve/server.py`).
- `tokenizer` is read by the server (`serve/server.py`, `if cfg.get("tokenizer")`).
- The server's other keys are optional: `log`, `parallel`, `expert_profile_save`, `vision`, `mcp_servers`.
- On a 31 GB PC, start the server inside a memory scope (`systemd-run --scope -p MemoryMax=...
  -p MemorySwapMax=0`). Two uncapped runs once froze that PC.

**The VRAM safety line.** `--vram-safe-mib N` or `STRATA_VRAM_SAFE_MIB=N` sets the free VRAM the engine leaves for other
programs. The default is 512 MiB, and 1024 MiB on Windows (`src/program/generate.cpp`, `kVramSafeDefaultMib`). The
About page shows it as "VRAM safety line" (`serve/engine_switches.py`). The automatic VRAM reserve is set from the
last run's lowest free VRAM plus this line.

</div>

### Qwen4 status

<div align="justify">

- **Works:** load, decode with the MTP draft head or with lookup drafts, the VRAM expert cache, the RAM and CPU paths for
  experts that are not on the card, the 262,144 context with `--kv int8`.
- **On Qwen4:** stand-ins and their learners (stand-in learner, subfit, learned mask), GPU look-ahead with a per-model
  learner, MTP drafts with MTP slots, fused top-8 router, mode by fit (all in RAM when it fits, else tiered), RAM tier,
  adaptive swaps, route prior (opt-in), low-rank copies (opt-in), HC up-projection and multi-token stream kernels (on by default; `STRATA_HC_UPMIX=0` and `STRATA_GR_UP75=0` turn them off).
- **Loop passes:** the code admits the Qwen4 shape (top-8 records, core layers 13-26). `--loop-adapter own` (no file) is the only mode that can run there, and it ran on a GPU on 16 Dec 2026 (two passes, four short prompts, answers correct, 55-73 tokens/s against 65-94 with the loop off; no quality claim). A trained adapter file is Qwen3.8's: its width (2560) is refused on Qwen4 at load. No Qwen4 adapter file exists yet.
- **DFlash2 (opt-in):** works on Qwen4: `--draft dflash2 --draft-model PACK`, the pack made by `tools/dflash2_gguf_to_pack.py` from the Unsloth conversion of RadixArk/Qwen4-35B-A3B-Dflash2. Measured on one RTX 3060 (17 Dec 2026, six prompts, GSQ-RCO IQ3_XXS): about 83% of the drafts it reaches are accepted (MTP: 80%), 3.0 tokens per round against 2.6, and 91 tok/s against 96 with the MTP head, so it is not faster than MTP on this card; the MTP head stays the default.
- **LoRA adapters:** `--lora PATH[:SCALE]` (repeatable; a PEFT folder or a llama.cpp GGUF LoRA), or a `"lora"` list in the server config. Applied at run time as extra low-rank products on the attention (QSA q/k/v/o), the GDN in_proj_qkv / in_proj_z / out_proj and the shared expert; refused with a reason: the router, routed experts, embeddings, the MTP head, DoRA, and the GDN in_proj_a / in_proj_b. With no `--lora` the output is byte-identical to the build without it.
- **Speed switches checked on Qwen4 (13 Dec):** seven switches (`STRATA_QFUSE`, `STRATA_B6_MMVQ_ROWS`,
  `STRATA_EXP_MODE`, `STRATA_GR_UP75`, `STRATA_QSA_ROWS`, `STRATA_HC_UPMIX`, `STRATA_HC_Q8`) run correctly or fall back
  with a note. `STRATA_HC_UPMIX` and `STRATA_GR_UP75` are on by default (=0 turns them off).
- **Shape check:** the start-up check refuses a model whose shape a compiled kernel lacks. Qwen4 starts like any model.
- **Not tested:** other quantizations (the GSQ-RCO IQ3_XXS build is the exception, see below), a second card, several requests at once, prompts near the full 262,144 window.

</div>

### GSQ-RCO builds

<div align="justify">

The GSQ-RCO builds of Qwen4-35B-A3B (ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) run on the same `strata` engine. Measured on
15 Dec 2026 with the IQ3_XXS build: 78 of 80 discovery questions right (the same as the Unsloth UD-Q4_K_XL build); exact-regime
perplexity 6.224 against 6.372 for the Unsloth file; with the file's own draft head, 112-117 tok/s with 86-89% of drafts accepted.

**Not working yet:** the native Q8_0 hyper-connection path (`--hc-q8`). Its perplexity came out at 416,348 (garbage). Do not use
it. Build the pack without it, as below.

**Build and pack.** Make the pack from the first shard with `--compat-bf16`. The n-gram table is file 2 of 2 and carries its
own split keys, so it sits beside file 1 (`Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`):

```bash
.venv/bin/python tools/iq_pack.py --gguf <path-to-gguf>/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf --out <qwen4-rco-pack-dir> --compat-bf16
```

**Draft head.** Convert the file's own draft head with `tools/mtp_rt_any.py --layout qwen4` (the command in
[Make the pack and the draft directory](#make-the-pack-and-the-draft-directory)); its output is the `--mtp` directory.

**Run.** Use [Run it](#run-it) with `--pack` and `--native` pointing at the GSQ-RCO files, `--mtp` at the converted draft head,
`--spec 4`, and an expert profile in identity order for `--expert-profile`.

The setup menu lists the Qwen4 builds as "not installable yet" until a release carries this engine; until then they are built
and packed by hand as above.

</div>

## What this fork adds

<table width="100%">
<tr>
<td align="center" width="25%"><h2>🧩 STAND-INS</h2>residency-aware expert substitution: router weight × logit gap ≤ budget (budget idea from RCO)</td>
<td align="center" width="25%"><h2>🔁 LOOPING</h2>weight-tied core-layer recurrence · loop adapter · <code>--loop-passes N</code> · off by default</td>
<td align="center" width="25%"><h2>🔭 LOOK-AHEAD</h2>learned router predictor: SSD → RAM → VRAM prefetch</td>
<td align="center" width="25%"><h2>📜 262K CONTEXT</h2>paged K/V streaming: 8-bit, 32,768 positions per layer in VRAM</td>
</tr>
</table>

<div align="justify">

**Stand-ins.** A missed expert is replaced by a resident one only when `router weight × logit gap ≤ budget`.
The budget is spent unevenly across layers from a measured per-layer error map, an idea taken from RCO. Fitting the
substitute to the layer's own output on calibration text is GSQ-inspired and has not shown a gain yet. The picking rule is
this fork's own. Works at 512, 384, 257, 256, 130 and 96 experts per layer (Qwen4 has 256; [status](#qwen4-status)).

**Looping.** The core layers run twice through a loop adapter (`--loop-adapter`), the recurrent core and adapter of [Alexey Fateev (alesha-pro)](https://github.com/alesha-pro/Strata), ported onto this engine. Off by default; the About page sets it:

| Switch | Choices | Meaning |
|---|---|---|
| **Loop passes** | Off, 2-8 | Off (1): one pass, adapter not loaded |
| **Pass 2 new picks** | normal, standin, none | experts only pass 2 picks: computed, a stand-in, or none (pass 2 takes pass 1's experts) |
| **Pass 1 picks in pass 2** | standin, all | pass-1 results reused, or every pick recomputed |

Measured on Qwen3.8-Flash-Next on one RTX 3060 (UD-Q4_K_XL): a decode window takes about 130 ms with the loop off, 168 ms on. We claim no quality gain.

**Looping** on Qwen4 is own mode only (no trained Qwen4 adapter exists); a short GPU run on 16 Dec 2026 was correct and about 25-35% slower. **DFlash2** on Qwen4 is opt-in and not faster than the MTP head on one RTX 3060 ([status](#qwen4-status)). **LoRA adapters** load with `--lora` ([status](#qwen4-status)).

**Also:** MTP speculation (up to 3 drafted tokens; `--mtp`, `--spec 4` for Qwen4) · conversation cache (a 45K-token follow-up
in about 0.4 s) · optional vision · the Monitor and About pages ([What you see](#what-you-see)).

**Memory and history (all off unless configured).** The memory's facts also feed the engine's n-gram index: the drafter drafts from them, and an optional bias (About > Engine switches > Facts bias) makes the model finish a stored sentence with the stored value ([docs/MEMORY.md](docs/MEMORY.md#facts-in-the-n-gram-index-the-engine-side)). A **conversation memory** keeps notes from earlier conversations, finds the best ones with
BM25 and puts them in the first user message, with a notice that they are quotations (`"memory_path"`;
[docs/MEMORY.md](docs/MEMORY.md)). The same notes are served as data by `POST /v1/memory/search` and can be listed, added, edited and
deleted through `/v1/memory/*`; a built-in `search_memory` tool for the web chat's model and a `strata_memory_search` tool for AI
assistants each have their own switch, and a `list_memory` tool shows the model what the memory holds. A **token history** (`--suffix-history`, 32 MiB at the default) lets the repeat drafter use text from earlier requests
([docs/TOKEN-HISTORY.md](docs/TOKEN-HISTORY.md)); it gave no speed-up on Qwen4 with MTP, and output is unchanged. An experimental **n-gram patch**
(`--ple-patch`, [docs/PLE-PATCH.md](docs/PLE-PATCH.md)) is off: no cheap way to write it worked, and the facts it could hold are already kept as notes. What each costs in RAM, and nothing when off:
[docs/FOOTPRINT.md](docs/FOOTPRINT.md). A template for your own harness: `tools/memory/harness_template.py`.

</div>

## Sequential donor hand-off (Qwen host, DeepSeek donor)

<div align="justify">

**What it is.** Two processes take turns on one 12 GB card: the Qwen4 host, and a DeepSeek-V4.1 donor that answers when a chat names it.

- Off by default. Nothing changes unless the host config has a `"sequential"` object.
- When a request names the donor, the host saves its session (SAVE), parks its share of the card (PARK), and gives its RAM back.
- The donor reads the conversation and answers. The host then takes the card back (UNPARK, checksum-verified) and serves the next request.
- A failed hand-off returns HTTP 502 and the host keeps serving.
- **Working on the card:** chats inside the 256-token native tail (donor answered with the right facts; Qwen's exact answers correct after hand-back).
- **Not working:** chats longer than the tail. Details and causes: "Not done" below and [docs/HANDOFF.md](docs/HANDOFF.md).

**Run it.** Both servers must already run; `scripts/sequential_demo.py` starts nothing.

1. Host (the Qwen4 `qwen4.json` above) adds the elastic VRAM and the park environment (PARK refuses without them):

   ```json
   "vram_elastic": true,
   "env": { "STRATA_VRAM_COMPLEMENT": "1", "STRATA_DENSE_VMM": "1" },
   "sequential": {
     "model": "deepseek-donor",
     "donor_url": "http://127.0.0.1:8097",
     "donor_key": null,
     "donor_slot_dir": "<absolute path, equal to the donor's slot_save_path>",
     "host_slot_dir": "<absolute path for the host's SAVE / RESTORE files>",
     "map_cmd": "<checkout>/tools/handoff/handoff_map_cli.py",
     "map_python": "<python with torch>",
     "map_device": "auto",
     "map_wrapper": null,
     "donor_reserve_mib": 0,
     "tail": 256
   }
   ```

   Other keys read by `serve/sequential.py`: `donor_key`, `map_mem_mib` (null = computed from free RAM), `map_timeout_s`, `donor_timeout_s`, `donor_sampling` (object: `temperature`, `top_p`, `min_p`), `donor_temperature` (old single-field spelling), `card_mib` (default: the card's total), `ram_mib` (default: no RAM step; set it to give RAM back). The `"model"` value is the request's model name that routes to the donor.

2. Donor (DeepSeek, its own process, port 8097, `--kv-grow` is the default and must stay on):

   ```bash
   STRATA_DS4_SLOT_KEEP=1 STRATA_DS4_SLOT_MIN=<value used> STRATA_DS4_SLOT_DIR=<donor_slot_dir>
   ```

   `STRATA_DS4_SLOT_MIN` must be at most the head length: a 259-token head was saved with 64 in the notes' setup (the default 1024 refused it). Give the donor its own slot directory, never a shared one: engine start deletes unmatched files. `DS4_ARENA_BANDS=1` (branch `handoff/ds-arena-bands`, default off) lays out the expert arena in two bands; measured on the donor alone, 337 to 361 slots and decode 4.43 to 4.74 tok/s, per-layer minimum 7.

3. Donor sampling defaults to temperature 1.0, top_p 0.95, min_p 0.05 (the model card's sampling plus the DeepSeek project's min_p). The old temperature 0.6 looped.

**Measured on one RTX 3060 12 GB, 31 GB RAM, 20-21 Dec 2026:**

| What | Result |
|---|---|
| Qwen PARK, default 2,795-slot cache | frees 6,864 MiB (drafter 1,106, dense 878, expert cache 4,880) in 281 ms |
| Qwen PARK, 686-slot cache | frees 1,984 MiB (drafter and dense only) |
| Qwen UNPARK | 6.1-6.6 s, checksum verify ok |
| Qwen answers before and after a park/unpark | four exact answers identical |
| Qwen decode with the dense switch on vs off | not slower (within noise) |
| Qwen RAM give-back with hold | 10.4 GiB |
| GPU K/V map converter vs CPU (2,573-token prefix) | about 0.2 s vs 1.9 s; differs from the CPU output in 15 of 4,934,150 bytes |
| Native hand-off (chat inside the 256-token tail): host SAVE / PARK / UNPARK | 148 ms / 262 ms / 0.65-6.5 s (verify ok) |
| Failed hand-off | HTTP 502; Qwen unparks and keeps serving |
| Concurrent donor read while Qwen decodes | 0.6-1.2 tok/s: measured and dropped |

**Not done** (the list is in [docs/HANDOFF.md](docs/HANDOFF.md)):

- The map path for chats longer than the 256-token tail has not run end to end on the card (host SAVE was refused by the RAM floor). A fix for APPEND after ADOPT is in, untested.
- The donor does not take Qwen's freed VRAM: its arena is laid out at start size. `--arena-max-mib` makes `/v1/vram` refuse on this pack because its experts are read in place; that needs an engine change in the DeepSeek engine.
- The donor's answers restate the request instead of writing long text. The cause is unresolved.
- Concurrent donor reads while Qwen decodes were dropped: the 12 GB card cannot hold both models' fixed costs (Qwen about 5.8 GB, DeepSeek about 4.1 GB, experts about 2.2 GB).
- The single-process `strata-duo` (one executable, both engines) is closed: it failed on the card (routing, shared environment, starved shares, memory kill). The approach changed to two processes.
- The dense ring for Qwen (`--dense-ring`) is a flag parser that refuses a partial ring. It is not built.
- The living model (Qwen3.8 experts brought in where they add quality) is paused, not delivered.

</div>

## Can Qwen3.8-Flash-Next run on an RTX 3060 12 GB with low RAM?

<div align="justify">

**Yes.** On one RTX 3060 12 GB with 30 GB of RAM and an NVMe SSD, this fork runs Qwen3.8-Flash-Next (Qwen 3.8 Flash Next,
125B) as the 78 GB IQ3_S at **50-70 tokens/s** (131K context; 262K fits). The experts that do not fit in RAM are read from
the SSD, and a look-ahead guesses ahead which ones. Measured on one PC: see [How fast](#how-fast) and the "Not tested"
list at the bottom.

**How much RAM does it need?** This fork was measured on 30 GB. Strata's setup recommends 64 GB for IQ3_S and says that
with less RAM it reads the rest from the SSD, much slower.

**Does it need a cloud service?** No. Everything runs on your PC. Setup downloads the model once from Hugging Face.

</div>

## Does it run on a 12 GB card with 31 GB of RAM?

<div align="justify">

**Yes, measured on one RTX 3060 12 GB with 31 GB of RAM and an NVMe SSD:** Qwen4-35B-A3B (Unsloth UD-Q4_K_XL, 262,144
context) runs at 110-138 tokens/s with MTP drafts, 140+ at peaks (13 Dec). The experts that do not fit on the card or in RAM
are read from the SSD, and a look-ahead guesses ahead which ones. See [How fast](#how-fast) and [Qwen4-35B-A3B](#qwen4-35b-a3b).

**Does it need a cloud service?** No. Everything runs on your PC. The model files are downloaded once.

</div>

> **Tested on one machine, with one model.** Other cards, AMD, Windows, macOS and other model sizes may work in upstream
> Strata; we have not run them, so we do not describe them here.

## How fast

<div align="justify">

Measured on one PC: RTX 3060 12 GB, i5-12400F, 31 GB RAM, NVMe (the machine is described below). Qwen4-35B-A3B, Unsloth UD-Q4_K_XL, 262,144-token context, 13 Dec 2026. Decode speed is the engine's own figure over whole answers; the prompts have exact answers and each answer was checked.

</div>

<table width="100%">
<tr><th align="left" width="980">Qwen4-35B-A3B, 13 Dec</th><th align="right" width="420">tokens/s</th></tr>
<tr><td align="left">MTP drafts (<code>--mtp</code>, <code>--spec 4</code>), whole answers</td><td align="right">110 – 138 (140+ at peaks)</td></tr>
<tr><td align="left">Lookup drafts (<code>--spec 4</code>, no <code>--mtp</code>)</td><td align="right">71 – 76</td></tr>
<tr><td align="left">Upstream Strata's Qwen4 path, same PC, per request (plain / with MTP)</td><td align="right">about 68 / 70</td></tr>
<tr><td align="left">This engine, per request, same PC (about 1.5 – 1.9x upstream)</td><td align="right">104 – 131</td></tr>
<tr><td align="left">Smaller PC, simulated 16 GB RAM / 8 GB VRAM, with stand-ins (ranks 3+) / without</td><td align="right">50 – 95 / 20 – 30</td></tr>
</table>

<table width="100%">
<tr><th align="left" width="730">Prompt read and drafts</th><th align="right" width="335">Measured</th></tr>
<tr><td align="left">A 351-token prompt</td><td align="right">about 0.55 s (about 640 tokens/s)</td></tr>
<tr><td align="left">Draft acceptance per reached position</td><td align="right">89 – 97%</td></tr>
<tr><td align="left">Routed experts served by the VRAM expert cache</td><td align="right">92 – 95%</td></tr>
</table>

<div align="justify">

Qwen3.8-Flash-Next, measured on the same PC (i5-12400F, 30 GB RAM, NVMe; the full list is below). A token is about ¾ of a word.
Every answer in these runs was read and checked.

</div>

<table width="100%">
<tr><th align="left" width="980">Qwen3.8-Flash-Next IQ3_S<br>131K context, 24 Oct</th><th align="right" width="420">tokens/s</th></tr>
<tr><td align="left">Code (a Python function, 500-650 tokens)</td><td align="right">52 – 55</td></tr>
<tr><td align="left">Reasoning (a two-train problem, ~1,000 tokens)</td><td align="right">66 – 71</td></tr>
<tr><td align="left">Story (a paragraph, 100-150 tokens)</td><td align="right">50 – 53</td></tr>
</table>

<table width="100%">
<tr><th align="left" width="980">Stage, same PC</th><th align="right" width="420">tokens/s</th></tr>
<tr><td align="left">Stock Strata, 10 Oct (32K)</td><td align="right">17.2</td></tr>
<tr><td align="left">I/O prefetch on (test T1)</td><td align="right">27.2</td></tr>
<tr><td align="left">Stand-ins from rank 2 + draft head</td><td align="right">44.6</td></tr>
<tr><td align="left">Merged version (SPEC 20 step 9o)</td><td align="right">58.4</td></tr>
<tr><td align="left">Final, 24 Oct</td><td align="right">50 – 70</td></tr>
</table>

<div align="justify">

The 111 GB UD-Q4_K_XL ran at 15–22 tokens/s (14 Nov, learners still cold); these rest on fewer runs than the 78 GB result.

</div>

<table width="100%">
<tr><th align="left" width="730">Long prompts (262K context, 20 Oct)</th><th align="right" width="335">Read in</th><th align="right" width="335">Answer written at</th></tr>
<tr><td align="left">8,554 tokens</td><td align="right">16.9 s</td><td align="right">52 - 54 tokens/s</td></tr>
<tr><td align="left">45,398 tokens</td><td align="right">67 - 68 s</td><td align="right">38 - 41 tokens/s</td></tr>
<tr><td align="left">The same 45K conversation, next turn</td><td align="right">0.4 - 0.5 s</td><td align="right">34 - 45 tokens/s</td></tr>
</table>

<div align="justify">

The first message of a chat is the slow part: it waits on the SSD for the model's experts. Follow-ups reuse what was
already read. A 262K context costs about 8% against 131K, because more of the attention's memory streams from RAM.

</div>

<details>
<summary><b>The machine</b></summary>

<table width="100%">
<tr><th align="left" width="980"></th><th align="left" width="420"></th></tr>
<tr><td align="left"><b>Graphics card</b></td><td align="left">NVIDIA GeForce RTX 3060, 12 GB (driver 610.57, CUDA 13.3)</td></tr>
<tr><td align="left"><b>Processor, RAM</b></td><td align="left">Intel Core i5-12400F (6 cores, 12 threads), 30 GB</td></tr>
<tr><td align="left"><b>Disk</b></td><td align="left">500 GB NVMe (WD Blue SN5000) on a PCIe 3.0 link; the model files live on it</td></tr>
<tr><td align="left"><b>System</b></td><td align="left">Rocky Linux 9.6, built with gcc-toolset-13</td></tr>
<tr><td align="left"><b>Engine</b></td><td align="left">Strata 0.1.45 (upstream, merged 17 Oct 2026) plus this fork's changes</td></tr>
<tr><td align="left"><b>Model</b></td><td align="left">Qwen3.8-Flash-Next, IQ3_S (about 3.5 bits per weight, 78 GB of files) by <a href="https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF">ISTA-DASLab</a></td></tr>
<tr><td align="left"><b>Model</b></td><td align="left">Qwen4-35B-A3B, Unsloth UD-Q4_K_XL (2 GGUF shards)</td></tr>
<tr><td align="left"><b>Context</b></td><td align="left">262,144 tokens (Qwen3.8: the longest prompt served here 114K; a community run served 196K)</td></tr>
</table>
</details>

<details>
<summary><b>Answer quality</b></summary>

<div align="justify">

Strata replaces some of a token's experts with similar ones already on the card to stay fast. In a small test (50 maths
questions, 30 coding questions, answers read by hand): 47 of 50 and 30 of 30 correct, against 48 of 50 and 30 of 30 with
nothing replaced. A test this small cannot show a difference of one or two answers either way. Since 24 Oct every JSON and
code answer in the structured-output checks has been valid. Detail: [SPEC.md](SPEC.md).

**Re-check on and off (9 Nov):** 3 short and 3 long answers (2,500 tokens each, a CPU explanation, a 150-line program, a
multi-step tank problem), run twice, every answer read in full with its thinking: all correct and clean in both settings
(no loops, stray tokens or broken words); 42-44 tokens/s with the re-check off, 31-34 with it on.

**MMLU-Pro (30 Oct): 87.1%** - 183 of 210 questions (15 from each of its 14 subjects), thinking on, 32K context,
temperature 0, the stand-ins on; every answer finished cleanly (no cut-offs or loops). For comparison, published Vals
scores: Qwen3.8-27B 84.3%, Qwen3.8 Max 88.6%.

</div>
</details>

## What you see

<p align="center"><img src="docs/media/portal-monitor.png" width="900" alt="The Strata app's Monitor tab while the model answers: 17.3 tokens per second on the recorder with the chart paper, five dials (GPU load, video memory, temperature, power, CPU), PCIe and disk read, the request table with 345 tokens per second of prompt reading, the map of the experts in video memory, and the decode timeline"><br>
<sub>The <b>Monitor</b>, photographed while the model answers a 10,000-token prompt: speed on the recorder and the chart paper, the dials, the requests with their hit rate, the map of the experts on the card, and the decode timeline of each layer.</sub></p>

<p align="center"><img src="docs/media/portal-about.png" width="900" alt="The Strata app's About page: every switch of the engine with its current value, its default and a short explanation, and the Reload button"><br>
<sub>The <b>About</b> page: every engine switch with its value, its default and what it does. Change one, press Reload, and the engine restarts with it.</sub></p>

## How it works

<div align="justify">

Qwen3.8 has 512 experts per layer and picks 10 for every token; Qwen4 has 256 and picks 8. Only some fit on the card.
Everything this fork adds is about the ones that do not.

</div>

<table width="100%">
<tr>
<td width="50%" valign="top">

<div align="justify">

**Stand-in experts.** A missing expert is replaced by one already on the card only when
`router weight × logit gap ≤ budget`. **For extra certainty**, the flip re-check (`"STRATA_FRAGILE_RECHECK": "1"`) recomputes
exactly the few tokens a stand-in could have flipped; with it on, the budget also tunes itself by measured speed and the
stand-ins, the mask and the substitute corrections keep learning. It is off by default since 9 Nov: on Qwen3.8 about a quarter slower, and every answer we read was correct either way.

</div>

</td>
<td width="50%" valign="top">

<div align="justify">

**A look-ahead that learns.** Experts 1, 2 and 4 layers ahead are guessed on the card and read from the SSD before they are needed: the router's score plus a correction learned live from real routing, falling back to the plain router if it does worse. A trained one for Qwen3.8 IQ3_S (about 4 MB) guessed **89 / 81 / 74%** of the needed experts 1 / 2 / 4 layers ahead, against **78 / 64 / 56%** for the plain router. Otherwise it starts empty and trains during calibration. Fetch it with `HOTROD_PREDICTOR_DOWNLOAD=1 ./setup.sh`; `STRATA_LA_LEARN=0` turns it off.

</div>

</td>
</tr>
<tr>
<td valign="top">

<div align="justify">

**Three tiers: card → RAM → SSD.** The hottest experts on the card, the next in a RAM tier sized from free memory, the
rest on the SSD. Swap rounds move a chat's experts onto the card in the background.

</div>

</td>
<td valign="top">

<div align="justify">

**Long prompts, long memory.** Prompts are read layer by layer, each layer's experts once, straight from the SSD.
Past 64K the attention's memory streams from RAM, and a long conversation resumes from a saved state in under a second.

</div>

</td>
</tr>
<tr>
<td valign="top">

<div align="justify">

**Draft and check.** A small draft head guesses the next words; the big model checks several at once.

</div>

</td>
<td valign="top">

<div align="justify">

**Nothing hand-set.** Budgets, reserves of RAM and video memory, and what the look-ahead learned are measured on your PC
and kept across restarts.

</div>

</td>
</tr>
</table>

<table width="100%">
<tr><th align="left" width="730">Needed experts guessed (live, 24 Oct)</th><th align="center" width="335">Plain router</th><th align="center" width="335">Learned look-ahead</th></tr>
<tr><td align="left">1 layer ahead</td><td align="center">77-79%</td><td align="center"><b>85-88%</b></td></tr>
<tr><td align="left">2 layers ahead</td><td align="center">66-69%</td><td align="center"><b>76-79%</b></td></tr>
<tr><td align="left">4 layers ahead</td><td align="center">55-58%</td><td align="center"><b>66-71%</b></td></tr>
</table>

<div align="justify">

Every change and its measurement: [docs/HOTROD-DETAILS.md](docs/HOTROD-DETAILS.md) · the predictor study:
[docs/PREDICTOR-EXPERIMENTS.md](docs/PREDICTOR-EXPERIMENTS.md) · the full log of ideas tried: [docs/perf-ideas.md](docs/perf-ideas.md) ·
earlier experiments from a separate fork: [docs/EARLIER-EXPERIMENTS.md](docs/EARLIER-EXPERIMENTS.md).

**New on Qwen3.8 (main branch, 22 Nov):** the engine tunes itself (an online tuner; calibration that runs by default and trains the learners on
your PC; a final check that keeps the chosen set only if it beats the defaults by more than 3%), the learned residency profile is
on for every model, the pin-segment reserve is computed, prompt stand-ins treat every token alike, co-prefill is on by default
and the batch windows accept drafts probabilistically. Fixes: a read-ahead copy race, a stale pin after a failed read, STOP before
QUIT, prompt-cache metadata, NaN kept a NaN in the bf16 conversions, the shared-expert combine's rounding, a GGUF header bounds
check, the PLE shard identity, the peer tier's reserve. From the commit log; each is not benchmarked on its own, and Qwen's decode
speed did not move with them (22 Nov, three prompts at 262K on UD-Q4_K_XL: 19.9 tokens/s against 19.3 on the 18 Nov build; a
13.6K-token read 343 against 338 tokens/s).

**New on Qwen3.8 (main branch, 9 Nov):** the flip re-check is opt-in (`STRATA_FRAGILE_RECHECK=1`; off: 42-44 vs 31-34 tokens/s on this
PC at 262K, answers correct in both); the shift cap is opt-in (`STRATA_SHIFT_CAP=1`); the stand-in learner learns from the
real experts again (it had read zeros since 8 Nov); a substitute-correction learner with a flip mode
(`STRATA_SUBFIT_APPLY=flip`, needs the re-check; it applies a pair's correction only where its own held-out test shows a
gain - none has on Qwen IQ3_S yet).

**New in v0.1.45-hotrod.2 (31 Oct):** the learned look-ahead v2 (trained with a rank-weighted loss) is the one setup
downloads; the expert placement comes from routing traces (`tools/placement/solve.py`); the Monitor's decode timeline
runs only when you press Record (it cost 5-13% always on). Opt-in: the draft head's experts in slots with the rest
computed exactly from RAM (`STRATA_MTP_SLOTS`, `STRATA_MTP_ZC`), and the look-ahead ring weighted by each layer's CPU
cost (`STRATA_RING_COST`).

</div>

### Every setting

<div align="justify">

Each model has its own config (`qwen4.json` above; Qwen3.8 uses `strata-iq3_s.json`): engine settings go in its `"env"` (a blank value means the
engine's default), engine flags in `"args"`, server settings at the top level. Every switch, flag and server key, with
its default and what it does: [docs/FEATURES-qwen.md](docs/FEATURES-qwen.md) (generated from the code by
`tools/features_ref.py`).

</div>

## Install

<div align="justify">

You need a recent NVIDIA driver, the CUDA 13 toolkit, gcc-toolset-13 (Rocky Linux 9; other distributions are untested),
**Python 3.10 or newer with venv** and free disk on an NVMe: setup refuses to start below **about 137-144 GB free** for IQ3_S on a PC whose
RAM cannot hold the experts (its low-RAM mode, like this 31 GB PC): the 84 GB download, a 50 GB copy of the experts it writes for that mode,
room for the MTP layer and, with pictures on, the vision files (setup.py's check, `need = to_fetch + MTP + vision + arena`; about 144 GB for a fresh install with pictures). Rocky / Alma / RHEL 9 ship `python3` as 3.9, which is
too old: install `sudo dnf install -y python3.12 python3.12-pip` first (`setup.sh` looks for `python3.13` down to
`python3.10` by name, then `python3`). The CUDA 13 toolkit and the NVIDIA driver are not installed for you.

Qwen4-35B-A3B is built and packed by hand: see [Qwen4-35B-A3B](#qwen4-35b-a3b). The `setup.py` installer is for Qwen3.8-Flash-Next.

</div>

```bash
sudo dnf install -y git gcc-toolset-13
git clone https://github.com/sangharshadhyeta/Strata-HotRod.git
cd Strata-HotRod
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

<div align="justify">

What was tested from an empty folder (13 Nov, RTX 3060, Rocky Linux 9, CUDA 13.3, gcc-toolset-13): the `git clone` and
`setup.sh --check` (which is how the Python problem above was found), a CMake configure of the clone with setup's CUDA flags,
and `setup.sh --model IQ3_S ... --build` in the fresh clone up to its disk check (PC check, the `.venv` and its packages, the
questions; it then stopped at the disk check, because this PC does not have that much free next to the files already on it: the
84 GB model download, the compile and the first start were **not** run from an empty folder). The engine and model on this PC were
installed by the same steps earlier.

</div>

```bash
sudo dnf install -y git gcc-toolset-13
git clone https://github.com/sangharshadhyeta/Strata-HotRod.git
cd Strata-HotRod
scl enable gcc-toolset-13 -- ./setup.sh --model IQ3_S --context 131072 --build --yes --no-start
```

<div align="justify">

- `--build` compiles this fork's engine; without it setup downloads upstream's, which lacks these changes. The compiled
  engine was checked against the one measured here: the same speed.
- For Qwen3.8 IQ3_S setup does not download the learned look-ahead by default: it starts empty on your PC, trains during the calibration and keeps learning. To start from the published one, run setup with
  `HOTROD_PREDICTOR_DOWNLOAD=1` (about 4 MB, SHA-256 checked, into `data/`; kept if the file is already there). It is the
  [`predictor-qwen38-iq3s-v3`](https://github.com/sangharshadhyeta/Strata-HotRod/releases/tag/predictor-qwen38-iq3s-v3) release (v2 trained for another week of real use).
- For 262K context set `--max-context 262144` in the config's `args`.
- `--model IQ3_S` is the size tested here. Setup says it wants a 64 GB PC; naming it is the consent, and it runs on 30 GB.
- `--models-dir /path/on/nvme` puts the model files elsewhere.

</div>

<div align="justify">

Then build the engine and make the pack and the draft directory, as in the sections above. The pack step also needs the
llama.cpp `gguf` package (`STRATA_GGUF_PY` can point to it). Save the config as `qwen4.json` (see
[Serve it with a config](#serve-it-with-a-config)); `--max-context 262144` is already in its `args`.

**Run** inside a memory limit (94% of RAM; two uncapped runs once froze this PC):

</div>

```bash
systemd-run --scope -p MemoryMax=$(awk '/MemTotal/ {printf "%dK", $2 * 0.94}' /proc/meminfo) -p MemorySwapMax=0 \
.venv/bin/python serve/server.py --engine strata --config qwen4.json \
--port 8080 --host 0.0.0.0 --api-key YOUR_KEY
```

<div align="justify">

When it prints `ready: http://127.0.0.1:8080/v1`, open `http://127.0.0.1:8080`. For this PC only, leave out `--host` and
`--api-key`.

</div>

<div align="justify">

**Qwen3.8-Flash-Next** runs the same way from its own config (`strata-iq3_s.json`), inside the same memory limit:

</div>

```bash
systemd-run --scope -p MemoryMax=$(awk '/MemTotal/ {printf "%dK", $2 * 0.94}' /proc/meminfo) -p MemorySwapMax=0 \
.venv/bin/python serve/server.py --engine strata --config strata-iq3_s.json \
--port 8095 --host 0.0.0.0 --api-key YOUR_KEY
```

<div align="justify">

When it prints `ready: http://127.0.0.1:8095/v1`, open `http://127.0.0.1:8095`. For this PC only, leave out `--host` and
`--api-key`.

</div>

<div align="justify">

**On your own PC** the engine fits itself to the machine; the first hour of use is that fitting, so it starts slower:

- **Measured at start:** the VRAM reserve (learned per card and context), the RAM tier (sized from free memory) and which
  experts sit on the card or in RAM (the most used first).
- **Measured while it serves (with the re-check on):** the stand-in budget and the mask's depth, each by an alternating
  speed test over the same stretch of text (the faster setting is kept only when it does not add flips). A faster or slower
  drive moves them where they belong on that machine. With the re-check off (the default) the values already learned are
  used as they are: the stand-in budget bounds the stand-ins, fixed (`"STRATA_ROUTE_BUDGET_FIXED": "0"` lets any resident
  stand-in in, about 3% faster).
- **Learned from your use:** the look-ahead, the mask and the stand-ins (below).
- **Learned files** sit in `data/`, named by the model's id: `standin-tune-<id>.txt`, `mask-learn-<id>.bin`,
  `standin-learn-<id>.bin`, `subfit-learn-<id>.bin`, `predictor-<id>.bin`, plus `ram-reserve.json`. They hold this machine's values: when you move an
  install to another PC, delete all but `predictor-<id>.bin` (the look-ahead belongs to the model and carries over) and
  let them relearn.
- **For better certainty, turn the flip re-check on** - add to the config's `"env"`:

  ```json
  "STRATA_FRAGILE_RECHECK": "1"
  ```

  The few tokens a stand-in could have flipped (6-8 in 100 here on Qwen3.8) are then recomputed with the real experts, and the learning below runs.
  On Qwen3.8 it costs about a quarter of the speed (31-34 instead of 42-44 tokens/s on this PC at 262K), and every answer we
  read was correct either way; the Qwen4 cost is not measured yet. Turn it on for long or high-stakes answers, or to let the engine keep fitting itself.
- **The learned mask** (7 Nov, CUDA; needs the re-check and route-resident stand-ins): each re-checked token
  measures how much the masked experts changed the output; the least harmful of the little-used experts are masked, the
  proven-harmless ones at every rank, and the depth follows the speed test. The look-ahead learns the picks that cost a read
  4x harder (`STRATA_LA_EXACT_W`, default 4) and gives the experts the mask removed no weight. `"STRATA_MASK": "0"` and
  `"STRATA_LA_EXACT_W": "1"` (the plain loss, no extra weight on costly picks) turn them off (do so on AMD or Apple). Opt-in (all need the re-check): `"STRATA_STANDIN_LEARN": "1"`,
  `"STRATA_STANDIN_BALANCE": "1"` (no gain shown yet) and `"STRATA_SUBFIT_APPLY": "flip"` (the substitute corrections).
- **What to watch** in the server log after a request (the tests and learners need the re-check on): `auto mask test` and `auto budget test` (each test's speeds and
  what it kept), `mask learn:` (share, masked, at all ranks, re-check divergence) and `look-ahead learner:` (its guess rates
  against the plain router).
- **Smaller machines:** lower `--max-context` first (the KV cache is the largest fixed cost); the engine needs room for the
  fixed weights first.

</div>

<div align="justify">

**Update:** `scl enable gcc-toolset-13 -- ./update.sh --build` (new code, engine rebuilt where it changed, model kept).

</div>

## Using it

<div align="justify">

Any OpenAI-compatible client works with **`http://127.0.0.1:8080/v1`** and your API key:

</div>

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"model":"strata","temperature":1.0,"top_p":0.95,"max_tokens":300,
       "messages":[{"role":"user","content":"Name the three largest cities in India."}]}'
```

<div align="justify">

- **Thinking** is on by default; the chat menu picks off, low, medium or high.
- **Sampling:** with no temperature set, the server uses the model card's sampling: temperature 1.0, top-p 0.95, top-k 20
  with thinking on, and 0.7 / 0.8 / 20 with it off (`MODEL_CARD_SAMPLING` in `serve/server.py`). Send temperature 0 for greedy decoding.
- **Reading while you type:** the chat page sends your draft as you pause, so Send only reads what changed. Programs can do
  the same with `"strata_prefill": true` (or `X-Strata-Prefill: 1`, or `/v1/prefill`).
- **Pictures (optional):** add a `"vision"` section to the config; a message can then carry an `image_url`
  ([docs/IMAGES.md](docs/IMAGES.md)).
- **One request at a time;** others wait their turn.

</div>

<div align="justify">

Every option: [docs/DETAILS.md](docs/DETAILS.md) (upstream's reference; it covers more than we tested).

</div>

<details>
<summary><b>Not tested</b></summary>

<div align="justify">

- Any other graphics card, any AMD card, Windows, macOS or another Linux.
- Any other model (DeepSeek-V4.1 is on the ds-v41 branch), or other quantizations of Qwen4 than the two measured
  (Unsloth UD-Q4_K_XL and the GSQ-RCO IQ3_XXS build).
- Several requests at once.
- Any other model or size (Q2_0, IQ2_XS, IQ3_XXS, Coder, Swift, Unsloth's files).
- Two graphics cards beyond one community run (2x RTX 3060 12 GB, issue #2: the peer tier, +2 to +4 tok/s decode, long-prompt reads 25-30% faster; see docs/SECOND_GPU.md).
- Qwen4-35B-A3B on any card other than the reference PC, or with other quantizations (the smaller-PC figures are a simulation, see [Qwen4](#qwen4-35b-a3b)).
- A prompt that fills the whole 262K window on the reference PC (the longest served here: 114K tokens; a community run served 196K in the 262K window on 64 GB, issue #2).

</div>
</details>

## Where this came from

<div align="justify">

This fork began as **[solid.cpp](https://github.com/sangharshadhyeta/solid.cpp)** (August to October 2026), a llama.cpp fork used
to find out what really works for a mixture-of-experts model that does not fit the card; the lessons that survived measurement
were ported into Strata one concept at a time. A copy of that work is kept on the
**[`legacy-solid` branch](https://github.com/sangharshadhyeta/Strata-HotRod/tree/legacy-solid)**: the illustrated write-up
([`index.html`](https://github.com/sangharshadhyeta/Strata-HotRod/blob/legacy-solid/index.html)), the formal Technical Note
([`print/technical-note.html`](https://github.com/sangharshadhyeta/Strata-HotRod/blob/legacy-solid/print/technical-note.html), with the references), solid.cpp's changed
sources and notes, **[CITATIONS.md](https://github.com/sangharshadhyeta/Strata-HotRod/blob/legacy-solid/CITATIONS.md)** (every project, paper, model and person
credited) and **[UPSTREAM.md](https://github.com/sangharshadhyeta/Strata-HotRod/blob/legacy-solid/UPSTREAM.md)** (exactly what is whose).

</div>

<p align="center"><img src="docs/media/lessons.svg" width="760" alt="Five lessons from solid.cpp and what each became in Strata-HotRod"></p>

<p align="center"><img src="docs/media/token-flow.svg" width="760" alt="How a requested expert is served: on the card, stand-in, RAM or SSD"></p>

<div align="justify">

**What this is not.** One PC, one card, one drive; AMD, Intel and Apple paths were not tested here. Figures are the author's own
measurements and have not been independently reproduced.

</div>

## Credits and license

<div align="justify">

Every project, paper, model and person this fork uses, in one place. This fork keeps Strata's [MIT License](LICENSE) and
copyright notice; a few parts and every model have their own licenses
([docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md#license)). Security: [SECURITY.md](SECURITY.md). The full list with exact
attribution is [CITATIONS.md](https://github.com/sangharshadhyeta/Strata-HotRod/blob/legacy-solid/CITATIONS.md) and
[UPSTREAM.md](https://github.com/sangharshadhyeta/Strata-HotRod/blob/legacy-solid/UPSTREAM.md) on the `legacy-solid` branch.

</div>

### Code this fork is built on

| Whose | What we use | License |
|---|---|---|
| **[Strata](https://github.com/Niko1221/Strata)** by Niko1221 and contributors | the Qwen engine this fork extends | MIT |
| **[alesha-pro/Strata](https://github.com/alesha-pro/Strata)** by Alexey Fateev (branch `feat/looped-qwen4exp`) | the looped core (`--loop-adapter`), its recurrent design and the adapter weights; ported onto this engine | MIT |
| **[Project Maya](https://github.com/mw00/project-maya)** by Peasant Smith (mw00) and contributors | the DeepSeek engine (notice kept in [`third_party/project-maya`](third_party/project-maya) on the DeepSeek branch) | MIT |
| **[llama.cpp / ggml](https://github.com/ggml-org/llama.cpp)** | parts of the engine; the picture encoder uses its `mtmd` | MIT |
| **[solid.cpp](https://github.com/sangharshadhyeta/solid.cpp)** (the author's earlier llama.cpp fork) | the measured lessons, ported one concept at a time | MIT |
| **[vLLM](https://github.com/vllm-project/vllm)** | a reference for the model's code | Apache-2.0 |

### Models

Qwen3.8-Flash-Next by the Qwen team, compressed by ISTA-DASLab. Qwen4-35B-A3B by the Qwen team, quantised to UD-Q4_K_XL by Unsloth. Each model keeps its own license.

### Prior art and papers

- [leloch/llama.cpp](https://github.com/leloch/llama.cpp) (moe-cache-pr): the original GPU-resident MoE expert cache.
- [thecodacus/llama.cpp](https://github.com/thecodacus/llama.cpp) (prefetch-experts, from the
  [Codacus](https://www.youtube.com/@Codacus) channel): expert prefetch overlapped with compute.
- [JustVugg/colibri](https://github.com/JustVugg/colibri): LFRU eviction and the Expert Atlas method; its
  [router-prediction experiment](https://github.com/JustVugg/colibri/issues/200) showed where a predictor stops paying.
- [FlashML-org/FreeToken](https://github.com/FlashML-org/FreeToken): the hit/miss split for expert uploads.
- [antirez/ds4](https://github.com/antirez/ds4): the three-tier layout and explicit reads instead of mmap.
- [aswinkumar99/qwen3.8-flash-next-expert-traces](https://huggingface.co/datasets/aswinkumar99/qwen3.8-flash-next-expert-traces)
  (CC-BY-4.0): the expert-predictor study on this model; the learned look-ahead uses its training target (the router's top-32
  scores plus a hinge), and `--expert-predictor on` downloads its published predictor.
- **RCO** ([2605.00649](https://arxiv.org/abs/2605.00649)): the idea of spending a fixed budget unevenly across layers
  (`STRATA_LAYER_SENS`); only the idea, with a measured error map instead of RCO's search.
- **GSQ** ([2604.18556](https://arxiv.org/abs/2604.18556)): inspired fitting the substitute to the layer's output; no gain
  shown yet.
- FlexGen ([2303.06865](https://arxiv.org/abs/2303.06865)) and MoE-Lightning ([2411.11217](https://arxiv.org/abs/2411.11217))
  for layer-by-layer prompts; Stream2LLM for reading the prompt while it is written; the expert-prefetch literature
  (Speculating Experts [2603.19289](https://arxiv.org/abs/2603.19289), PILOT / Fate
  [2502.12224](https://arxiv.org/abs/2502.12224), FineMoE, SP-MoE [2510.10302](https://arxiv.org/abs/2510.10302), ProMoE,
  PowerInfer-2).

### Community

- [TawusGames](https://github.com/TawusGames): reported the SYCL link error and benchmarked and debugged it on an Arc B580
  ([#13](https://github.com/sangharshadhyeta/Strata-HotRod/issues/13);
  [docs/INTEL_ARC.md](docs/INTEL_ARC.md#hotrod-results-from-the-community)).
- [mpisat](https://github.com/mpisat): benchmarked this fork on an RTX 3060 and carried the Arc Pro B50 testing through the
  SYCL fixes and the prompt-reading port ([#7](https://github.com/sangharshadhyeta/Strata-HotRod/issues/7)).

- [lombalo](https://github.com/lombalo): asked for Qwen4-35B-A3B and the ISTA-DASLab GSQ-RCO builds, ran the first GSQ-RCO file on this engine with its
  own MTP head on an RTX 4060 Ti 8 GB (114 tok/s,
  [bench/results/2026-12-13-community-rtx-4060ti-qwen4-gsq-rco](bench/results/2026-12-13-community-rtx-4060ti-qwen4-gsq-rco/README.md)),
  and reported the format and CUDA changes it needed ([#16](https://github.com/sangharshadhyeta/Strata-HotRod/issues/16)) and the optional MTP
  download ([#21](https://github.com/sangharshadhyeta/Strata-HotRod/issues/21), `--no-mtp`).

The author has no Intel hardware; Intel Arc testing is community work.

### Authorship

The author's part, about 540 commits in solid.cpp and about 630 (Qwen) and 120 (DeepSeek) on top of Strata, was done with
Claude Code as an AI coding assistant.

<details>
<summary><b>Later research that points the same way as the stand-ins</b></summary>

<div align="justify">

These are independent papers, read after the stand-ins were built. They support the idea that a pretrained mixture-of-experts
model tolerates a changed tail of experts; none of them tests substituting by what is resident on the card, so they are
supporting evidence and not a proof of the rule used here.

</div>

<div align="justify">

- **Expert-Sample** (Certain Head, Uncertain Tail, [2602.02443](https://arxiv.org/abs/2602.02443)): keeps the top
  `k/2 + 1` experts of a token fixed and replaces the rest with others drawn from a wider rank pool, with no training. On
  Qwen3-30B-A3B, Qwen3-Next-80B-A3B, GPT-OSS-20B and Ling-Lite-1.5 the problems a model already solved stayed solved (the
  drop was 0.1% on the two models where the authors report it). It is the same shape as the stand-in rule, an exact head and a
  substituted tail; they substitute for diversity, the stand-ins substitute by residency.
- **Roster of Experts** ([2509.17238](https://arxiv.org/abs/2509.17238)): perturbs the router of a pretrained MoE with Gumbel
  noise at inference and treats the result as an ensemble, again without training.
- **Elbow routing** ([2608.04401](https://arxiv.org/abs/2608.04401)): a training-free rule that uses fewer experts when the
  router is confident (7.6 of 8 on average on one small model, within 0.33 points of accuracy). It spends exactness where the
  router weight is large, as the stand-in budget does.
- **C3PO** ([2504.07964](https://arxiv.org/abs/2504.07964)): re-mixes the routing weights of a pretrained MoE per sample at
  test time and reports accuracy gains, so a model's routing choices are not fixed points.
- **HOBBIT** ([2411.01433](https://arxiv.org/abs/2411.01433)): mixed-precision expert offloading. It scores each expert by
  its gate weight, keeps the important ones exact, loads the medium ones at lower precision and skips only the least
  important, with thresholds on the cumulative gate weight. That is the same idea as `STRATA_TAIL_WEIGHT` (skip by router
  weight, not by rank); HOBBIT swaps in low-precision copies where this fork skips or substitutes a resident expert. The
  authors report that skipping about 10% of the experts costs more than 1% perplexity; the threshold here is a setting
  for that reason, and the default has not been shown to be free of cost.
- **Cache-conditional experts** ([2412.00099](https://arxiv.org/abs/2412.00099)): biases a pretrained MoE's routing toward
  experts that are already in the cache, with no training, and reports more than half of the cache misses removed for a small
  perplexity cost (0.1 to 3%). It is the closest published relative of the stand-ins, which also trade a missed expert for
  one that is resident; they bias the router, the stand-ins replace the expert after routing.
- **GSQ** ([2604.18556](https://arxiv.org/abs/2604.18556)) and **RCO** ([2605.00649](https://arxiv.org/abs/2605.00649)): two papers from
  the same group. GSQ is a post-training scalar quantizer that learns, per weight, which grid point to take (Gumbel-Softmax
  relaxation) against a block-output reconstruction loss on calibration text. RCO allocates a fixed budget (bits per layer or
  expert, or experts kept) by optimising the allocation against the model's own calibration loss, with the weights themselves
  left untouched. `STRATA_LAYER_SENS` borrows only RCO's idea of spending a fixed budget unevenly across layers, using a
  measured per-layer error map instead of RCO's gradient-based search, and the engine's per-layer learning (`STRATA_LAYER_LEARN`) now measures that error itself from the work it does anyway, so each layer settles on its own skip threshold. GSQ's idea of choosing the rounding against block-output reconstruction on calibration text, and RCO's of spending a fixed budget unevenly, are what the data-aware low-rank copies (`STRATA_LOWRANK`, 4-bit factors fitted against the layer's own activations) borrow; the copies are opt-in and not shown to beat skipping in the engine.
</div>
</details>

<details>
<summary><b>Research behind the memory, the token history and the n-gram patch</b></summary>

<div align="justify">

- **Delta N-gram** ([2610.31125](https://arxiv.org/abs/2610.31125)): the sparse patch on the n-gram table and its blend-and-decay update, which `--ple-patch` implements; the paper's trained writer is not built here.
- **Temporal Validity in Retrieval Memory** ([2606.26511](https://arxiv.org/abs/2606.26511)) and **STALE** ([2605.06527](https://arxiv.org/abs/2605.06527)): why a memory must treat a changed fact differently from a duplicate; the memory's newer-wins rule and its stale-fact test follow from them.
- **EngramEdit** ([2610.10533](https://arxiv.org/abs/2610.10533)): fact editing in n-gram memory, read as related work.

What was taken, what was not, and what our tests found: [docs/RESEARCH-memory.md](docs/RESEARCH-memory.md).

</div>
</details>
