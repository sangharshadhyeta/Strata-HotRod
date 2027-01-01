<table align="center">
<tr>
<td width="110" align="center"><a href="https://github.com/lombalo"><img src="https://github.com/lombalo.png?size=200" width="90" alt="lombalo"></a><br><sub><b>lombalo</b></sub></td>
<td><b>Smaller Qwen4 MTP draft vocabulary</b><br>
Measured by lombalo on an 8 GB card, Persian generation: 96.7 tok/s with 32K tokens vs 89.1 with the full vocabulary, draft head VRAM 52.5 vs 245.5 MiB.<br>
Files: <a href="https://huggingface.co/lombalo/Qwen4-35B-A3B-HotRod-Draft-Vocab">Qwen4-35B-A3B-HotRod-Draft-Vocab</a> (you may test them)</td>
</tr>
<tr>
<td width="110" align="center"><a href="https://github.com/jonotonfoto"><img src="https://github.com/jonotonfoto.png?size=200" width="90" alt="jonotonfoto"></a><br><sub><b>jonotonfoto</b></sub></td>
<td><b>Long agent sessions and prompt reading</b><br>
Measured by jonotonfoto on a 16 GB card under Windows with Qwen3.8: after three context compactions decode held at 60.2 tok/s with their opt-in switches vs 38.0 without, and a cold 90K-token prompt was read in 96.4 s vs 137.1 s.<br>
Files: <a href="https://github.com/jonotonfoto/Strata-HotRod">their fork</a> (you may test them)</td>
</tr>
<tr>
<td width="110" align="center"><a href="https://github.com/adrianhoehne"><img src="https://github.com/adrianhoehne.png?size=200" width="90" alt="adrianhoehne"></a><br><sub><b>adrianhoehne</b></sub></td>
<td><b>A second GPU as a shelf for experts</b><br>
Measured by adrianhoehne on an RTX 3060 plus a second card that only holds experts: a cold 95K-token prompt was read in 293 s vs 325 s, with the second card carrying half of the experts that did not fit in RAM.<br>
Files: <a href="https://github.com/adrianhoehne/Strata-HotRod/commit/ca0d7fdc5">the commit</a> (you may test it)</td>
</tr>
<tr>
<td width="110" align="center"><a href="https://github.com/crhy"><img src="https://github.com/crhy.png?size=200" width="90" alt="crhy"></a><br><sub><b>crhy</b></sub></td>
<td><b>Faster prompt reading and CPU decode</b><br>
The three Q/K/V projections of prompt reading merged into one GPU product, with a switch to compare against the old path, and one-token CPU expert windows decoded once, bit-identical to ggml.<br>
Files: <a href="https://github.com/crhy/Strata-HotRod/tree/ab02-qkv-fusion">the branch</a> (you may test it)</td>
</tr>
<tr>
<td width="110" align="center"><a href="https://github.com/phzfi"><img src="https://github.com/phzfi.png?size=200" width="90" alt="phzfi"></a><br><sub><b>phzfi</b></sub></td>
<td><b>Sparse prompt reading (research prototype)</b><br>
A small draft model scores chunks of a cold prompt and the large model reads only the best ones. phzfi estimates about 1.1 to 1.2x at 45K tokens; it is built but not yet run on a GPU.<br>
Files: <a href="https://github.com/phzfi/phz-strata-mithril/tree/phz-strata-mithril">the branch</a> (you may test it)</td>
</tr>
</table>

<p align="center"><img src="docs/media/hotrod-hero.gif" width="380" alt="Strata Hot Rod: the Strata hexagon in fire and ice"></p>

<h1 align="center">Strata-HotRod: the living model</h1>

<h3 align="center">A 35B model that borrows experts from a much larger one, on one 12 GB card.</h3>

<p align="center"><b>This is the experimental <code>living-model</code> branch.</b> It runs and answers correctly in our tests, but
it has <b>not</b> yet shown that the borrowed experts make the small model smarter. For the released engine, the speed
tables and the full install guide, use the <a href="https://github.com/sangharshadhyeta/Strata-HotRod/tree/main"><code>main</code> branch</a>.</p>

<p align="center">
  <a href="#what-it-does">What it does</a> ·
  <a href="#where-it-stands">Where it stands</a> ·
  <a href="#set-it-up">Set it up</a> ·
  <a href="#settings">Settings</a> ·
  <a href="#sequential-donor-hand-off-qwen-host-deepseek-donor">Hand-off</a> ·
  <a href="#credits-and-license">Credits</a>
</p>

---

## What it does

**Qwen4-35B-A3B is the host.** It writes every token. Three things are added around it:

1. **Loop Detection.** The engine watches which experts the router picks first. When that pattern keeps churning for a long
   stretch, the middle layers (12-27) run a second pass. It reads model state only, never the text. With two chats at once
   each has its own detector, and only the chat that fires gets the second pass.
2. **Donor experts.** At chosen host layers, experts from **DeepSeek-V4.1-Flash** are run on the host's state and their
   output is added back. A fitted linear map translates the host's state into the donor's space, and a second one translates
   the answer back. Neither model's weights are changed. Qwen's own experts are never replaced, and the number of donor
   experts per token follows the router's confidence.
3. **Tiers for both.** Donor experts sit in the same kind of tiers as the host's: card, RAM, SSD. The full K/V cache can
   live in a file on the SSD, so RAM is left for experts.

By default the donor joins only in the windows the detector fires on.

## Where it stands

One PC: RTX 3060 12 GB, 30 GB RAM, NVMe, 262,144-token context. Each figure is from one or a few runs (1-2 January 2027).

| What | Measured |
|---|---|
| Host alone, one long reasoning question (a calendar count) | about 95-97 tokens/s, correct |
| Donor on 3 layers, every window | 64 tokens/s, correct |
| Donor on all 16 layers, every window | about 14 tokens/s, correct |
| Two chats at once, Loop Detection on, neither looping | 49 and 39 tokens/s, both correct |
| 5 hard MMLU-Pro questions: host alone / donor always / donor on looping | 1 of 5 / 2 of 5 / 1 of 5 |

Read the last line for what it is: five questions prove nothing either way.

**What does not work well yet**

- **The maps fit poorly.** Held-out R2 is about 0.13-0.35 into the donor and 0.05-0.31 back. This is the main limit.
- **The detector is weak.** In the five-question run it never fired. Lowering its line makes it fire on healthy text too
  ([docs/LOOP-SIGNAL-2.md](docs/LOOP-SIGNAL-2.md)).
- **16 layers are slow.** The donor's card slots switch off there and donor experts are read from the SSD.
- **Only this hardware has been tried.** NVIDIA only.

## Set it up

You need a 12 GB NVIDIA card, about 30 GB of RAM, a fast NVMe drive and room for both models (the donor alone is about
210 GB). The donor pack step was re-run and matched the pack we use; the whole sequence has **not** been run from a clean
machine.

### 1. Build this branch

```bash
git clone -b living-model https://github.com/sangharshadhyeta/Strata-HotRod.git && cd Strata-HotRod
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF \
  -DSTRATA_MMQ_KQUANTS=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_Q6K_EXPERTS=ON -DCMAKE_CUDA_ARCHITECTURES=86-real
cmake --build build --target strata -j
```

`86-real` is the RTX 30-series; set your card's. The Python packages are the ones in `main`'s install guide.

### 2. The host: Qwen4-35B-A3B

Ours is `UD-Q4_K_XL` of
[Qwen4-35B-A3B-Uncensored-Heretic-v3](https://huggingface.co/OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF).

```bash
python tools/iq_pack.py --gguf <qwen-gguf>-00001-of-00002.gguf --out <qwen-pack>
python tools/mtp_rt_any.py --layout qwen4 --gguf <mtp-gguf> --out <mtp-rt>
```

### 3. The donor: DeepSeek-V4.1-Flash-1214

Download the `IQ2_XXS-Engram-Q3_K` files (7 shards) of
[AtomicChat's Uncensored GSQ-RCO GGUF](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF).
The pack (an index, not a copy of the weights) is made with the tool on the `ds-v41` branch, then one more file with the
tool on this branch:

```bash
git worktree add ../ds-tools origin/ds-v41
python ../ds-tools/tools/dsv41/pack_gguf.py --model <donor-gguf-folder> --out <donor-pack>
python tools/qdh/gate/ds4_native_pack.py <donor-pack> > <donor-pack>/native_experts.txt
```

### 4. The maps

The 128 fitted maps are a 2 GB download from the
[`living.maps.1` release](https://github.com/sangharshadhyeta/Strata-HotRod/releases/tag/living.maps.1).

```bash
tar -xf living-maps-1.tar && cd living-maps && sha256sum -c SHA256SUMS
sed -i 's#@DONOR_PACK@#<donor-pack>#; s#@DONOR_GGUF_DIR@#<donor-gguf-folder>#' share.spec
```

### 5. Run it

Save as `living.json`:

```json
{
 "exe": "<checkout>/build/strata",
 "cwd": "<checkout>",
 "args": ["--pack", "<qwen-pack>", "--native", "<qwen-gguf>-00001-of-00002.gguf",
          "--expert-cache", "auto", "--prefill", "auto:16384", "--max-context", "262144", "--kv", "int8", "--kv-grow",
          "--mtp", "<mtp-rt>", "--spec", "4"],
 "tokenizer": "<qwen-pack>/tokenizer",
 "model_name": "qwen4-35b-a3b",
 "env": {"STRATA_LOOP_SKIP": "detector", "STRATA_QDH_ROW": "<path>/living-maps/share.spec", "STRATA_QDH_READAHEAD": "1"}
}
```

```bash
python serve/server.py --engine strata --config living.json --port 8080
```

Add `"parallel": 2` for two chats at once. On a 30 GB PC start it inside a memory scope
(`systemd-run --scope -p MemoryMax=... -p MemorySwapMax=0`).

## Settings

All of these are on the About page; the names are the environment variables.

| Setting | Default | What it does |
|---|---|---|
| Extra layer passes (`STRATA_LOOP_SKIP`) | off; set to `detector` above | Loop Detection: the second pass only while the detector says the chat is looping |
| Use the donor (`STRATA_QDH_DONOR_WHEN`) | `looping` | `always` brings the donor into every window |
| Donor layer cutoffs (`STRATA_QDH_MIN_FWD_FIT`, `STRATA_QDH_MIN_RET_FIT`) | 0.15 | A layer runs only if both its maps fit this well. At 0.15: layers 14, 18 and 23. At 0: all 16 |
| Donor RAM store (`STRATA_QDH_POOL_RAM_MIB`) | 3000, from the spec | RAM for donor experts; the rest come from the SSD |
| K/V on the SSD (`STRATA_KV_HOST_FILE`) | on | Keeps the full K/V copy in a file in the model's folder |

Everything else behaves as on `main`.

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

Qwen3.8-Flash-Next by the Qwen team, compressed by ISTA-DASLab. The living model here uses Heretic v3 (OS-Software) of Qwen4-35B-A3B, and the uncensored GSQ-RCO build of DeepSeek-V4.1-Flash-1214 by AtomicChat as donor. Qwen4-35B-A3B by the Qwen team, quantised to UD-Q4_K_XL by Unsloth. Each model keeps its own license.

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
