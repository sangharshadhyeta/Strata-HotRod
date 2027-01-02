# NemoChonk Nano: the native engine path

This branch (from HotRod main ac67d5ca) runs [NemoChonk-Nano-95B-A7B](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF)
inside HotRod's own `strata` binary: HotRod's GGUF reader, HotRod's i-quant kernels, HotRod's serve protocol.
There is no NCX/Strata submodule and no second runtime.

Two paths exist, built by the same option (`-DSTRATA_NEMOCHONK=ON`, Linux x86-64, CUDA, `STRATA_NATIVE_EXPERTS`):

| Entry | What it is |
| --- | --- |
| `strata nemo MODEL.gguf --tokens ...` | the CPU reference decoder (`src/nemochonk/native.cpp`): one token at a time, every matrix on the host, exact oracle for parity checks |
| `strata --native MODEL.gguf ...` | the native engine (`src/nemochonk/engine.cu`): picked automatically from the GGUF's `general.architecture = nemochonk` (the same family switch Qwen3.6 uses), speaks `--serve` |

## How the engine runs it

* **Dense weights on the GPU.** Every projection, the shared experts and the head (~2.5 GiB for IQ3_S) are
  uploaded at load; the token embedding (BF16, 1.6 GiB) stays in the mapped GGUF and is read on the host.
* **Routed experts: GPU slots + CPU pool.** The 512 experts per MoE layer stay in the mapped GGUF; the ones held
  in GPU slots run there (`iq_grouped` for decode, `iq_grouped_multi` for a prompt chunk: each resident expert's
  weight rows are read once and applied to every token of the chunk that picked it), the rest run with HotRod's
  AVX2 i-quant rows (`iq256_rows`, Q8_K activations) on an OpenMP pool at the same time.  Both write the same
  per-token parts buffer and one GPU combine kernel sums the ten weighted parts per token.
* **GPU kernels** (in `engine.cu`): the hyper-connection read/write, GDP (4-tap conv + SiLU, 3 Householder
  updates per group, decay, gate, RMSNorm), DSA (K/V/indexer append, indexer scores, sparse attention over the
  selected cells), MoE routing and combine, dense FFN, head.  Quantized matvecs go through `iq_mmvq`
  (IQ3_S/IQ3_XXS/IQ2_S/IQ2_XXS/IQ4_XS/Q4_K/Q8_0), BF16 ones through `bf16_gemv_fp32_mmvf_multi`, F32 ones
  (router, indexer.proj) through a small GEMV kernel.
* **Arithmetic** follows llama.cpp b13804 `src/models/nemochonk.cpp` and the reference decoder (the two were
  compared when this engine was written: same GDP, DSA, MoE, relu-clamp-tanh activation, diagonal hc mix, no RoPE).
* **Sampling** uses the same HotRod chain (penalties, top-k, top-p, min-p, temperature), with a full-vocabulary
  GPU draw for Nemo's default untruncated top-k/top-p settings. Explicit small top-k and greedy use the shared
  sampler; arbitrary wide top-k/nucleus and extended penalty windows use the host fallback.
* **Serve protocol** (`--serve`): `INFO context=N`, `READY <ctx> stop`, `GEN <max_new> [key=value ...] <ids>`,
  `PP <done> <total> <ms> <tok/s>`, `T <id>`, `DONE <generated> <prompt> <prompt_ms> <decode_ms> <finish> 0 0 <reused>`,
  `STOP`, `QUIT`, `ERR <msg>`.  A new prompt that extends the held tokens reuses their state.
* **Prompt reading** defaults to chunks of 32 tokens (`iq_mmvq` / `iq_grouped_multi` multi-column kernels);
  decode is one token.  With `--expert-slots 0` a prompt chunk runs all its routed experts on the CPU pool.
  With slots, a prompt chunk routes on the device too (`k_route_topk_t`: one block per token, the weights to
  device memory, the ids and the latent rows to pinned memory, one publish flag per token) so the host builds
  the expert buckets without a stream sync while the GPU runs the shared expert; the resident experts run in
  `iq_grouped_multi` (bucketed by column count, 8-lane rows for the short up projection) and the misses on the
  CPU pool at the same time.
* **GPU expert slots** (`--expert-slots N`; default: as many per MoE layer as free VRAM allows after a 512 MiB
  reserve; `0` = none).  Each slot holds one expert's up and down matrices; on decode the selected experts in
  slots run on the GPU (`iq_grouped`, one launch for all resident experts of the layer, a null-pointer mask for
  the rest) while the misses run on the CPU pool at the same time, and a GPU combine kernel sums all ten
  weighted parts.  Slots fill on first use, or from a STRP v1 profile (`--expert-profile FILE`, the same format
  `strata nemo --expert-profile-save` writes); `--expert-profile-save FILE` writes the routing counts of the run.
  An admission stages the expert in pinned memory and copies it to its slot on a second stream (a worker
  thread), so the copy overlaps the compute stream; the expert is used from the next token on, and the top of
  `forward` orders every completed copy before the compute stream (non-blocking: a prompt chunk that queues
  hundreds of admissions never waits for the worker; experts whose copy is still in flight run on the CPU).
  A slot is replaced least-recently-used on a second miss (the copy is ordered after the token that still reads
  it), so a real prompt keeps the hottest experts of each layer in VRAM.
* **KV cache** (`--kv f32` default, `fp16`, `int8`, `q4_0`, `k8v4`): the eight DSA layers keep K (256), V (256)
  and the indexer row (128) per position.  Bytes per token: f32 20.5 KB, fp16 10.25 KB, int8 5.44 KB (ggml q8_0
  blocks of 32 for K, V and the indexer), q4_0 3.39 KB (K and V as ggml q4_0 blocks after the orthonormal
  256-point Hadamard rotation: the query is rotated the same way and the attention output rotated back, so the
  scores are unchanged; the indexer stays q8_0), k8v4 4.42 KB (int8 K for the attention scores, rotated q4_0 V, as
  the main engine's k8v4).  The recurrent GDP state stays f32.  `fp16` is the About page's default word for
  `--kv`; the engine's own default stays f32.  Quantized formats change the logits a little (rounding of the
  cached rows); the f32 path is byte-identical to before.
* **CUDA graphs for decode** (T == 1; `--no-graph` turns them off): per MoE layer segment one graph
  (the previous MoE layer's tail, the non-MoE layers between, the next MoE layer up to the shared + grouped
  experts).  **Routing runs on the device** (`k_route_topk`): sigmoid + bias + top-10, the weights, and the
  grouped-expert pointers from the layer's residency table; the ids go to pinned memory with a flag, so the host
  only spins for them, runs the CPU misses (while the GPU runs the shared expert and the grouped experts) and
  queues the next segment.  No stream sync between the router and the experts.  Past IDX_TOPK (2048) the DSA
  layers select their cells with the indexer on the device too (`k_idx_scores_dev` + `k_idx_topk`: a radix select
  on the score keys with ties by lower index), so a second graph set (`g_seg_long`, captured on first use) covers
  long-context decode; the prompt path uses the same device selection (`k_idx_topk`, `k_dsa_ids_ident`).
* **Merged attention projections**: the four input projections of a layer (q, k, v, gate / aq, ak, av, iq_k)
  share `n_in = H`, so when their quant types match they run in one launch over the concatenated rows
  (`iq_mmvq_shared_x`, bitwise the same row dots as the per-matrix calls).
* **`--bench-gpu N`**: GPU-side diagnostic.  Times single dense matvecs (`quantize + mmvq`), the shared +
  grouped experts of one MoE layer, the prompt-chunk pieces at 8 columns (`pp_gdp_attn`, `pp_dsa_attn`,
  `pp_shexp`, `pp_ffn_dense`, `pp_exp_up8`, `pp_exp_dn8`), and the whole decode graph sequence with no host
  syncs, and prints the GB/s of the bytes each reads.
* **`--bench-tg` warm-up**: the first tokens also fill the slots; `--bench-warmup N` (default 1) runs N tokens
  before timing, and the line prints route / admission time, the slot hit rate and the captured `pre` graph count.
* **`--bench-pp`** prints the CPU expert time, the routing wait, admission and drain time and the slot hit rate;
  `--bench-pp-varied` uses varied token ids (the default repeats token 1, so every chunk routes to the same ten
  experts per layer and the hit rate is ~100%; varied ids show the real prompt hit rate and miss cost).

## Build

```bash
export MODEL="$HOME/nemo/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf"
export STRATA_GGML_DIR="$HOME/Strata-HotRod/build/_deps/strata_llamacpp-src"
export CUDA_ARCH=89 JOBS=8
bash tools/build_nemo_native.sh "$MODEL"
```

The script configures the common `build` directory with `STRATA_NEMOCHONK=ON`, builds `strata` and then runs the
reference `--check` on the model.  After an incremental edit only `engine.cu` changes:

```bash
cmake --build build --target strata --parallel 8
```

### Existing server config after an incremental build

Setup uses the common installed `engine/strata` (or `engine-cuda12/strata`), preserving existing model families and the vision encoder. For an existing config, normal setup/start migrates it after checking family support. A manual incremental build can use the common `build/strata` directly, or rebind to the installed executable:

```bash
python3 tools/nemo_rebind.py --config strata-nemochonk-iq3_s.json --exe build/strata --kv int8 --reserve 600
./run-nemochonk-iq3_s.sh
```

The migration verifies the binary's family list, makes a backup and leaves every other model's config untouched.
For deterministic cache validation after a build:

```bash
python3 tools/test_nemochonk_serve.py --model "$MODEL" --kv int8
```

## First runs

```bash
# 1. header / metadata / tensor-layout validation (no compute)
build/strata --native "$MODEL" --check

# 2. parity: the same prompt through the reference (CPU) and the native engine (GPU dense + CPU experts)
build/strata nemo "$MODEL" --tokens 1 --predict 8 --pool-workers 9
build/strata --native "$MODEL" --tokens 1 --predict 8 --pool-workers 9 --max-context 4096

# 3. speed: decode and prompt (the bench line prints the CPU expert ms, GPU wait ms and the slot hit rate;
#    --bench-warmup 16 fills the slots before the timed tokens, for the steady-state decode rate)
build/strata --native "$MODEL" --bench-tg 64 --pool-workers 9 --max-context 8192
build/strata --native "$MODEL" --bench-tg 64 --bench-warmup 16 --pool-workers 9 --max-context 8192
build/strata --native "$MODEL" --bench-pp 256 --pool-workers 9 --max-context 8192

# 4. expert profile: save the routing counts of a real prompt, then stage the hottest experts at start
build/strata --native "$MODEL" --tokens 1,36,3745,1322,3,16604,4 --predict 32 --pool-workers 9 \
    --expert-profile-save "$HOME/Strata-data/nemo/nano.strp"
build/strata --native "$MODEL" --bench-tg 64 --pool-workers 9 --expert-profile "$HOME/Strata-data/nemo/nano.strp"
```

The top-5 logits of the two runs differ a little (Q8_K on the CPU against Q8_1 on the GPU, different summation
orders); the greedy tokens should agree.  Report any divergent first token.

## Server / web UI

NemoChonk is a family with its own engine path in `setup.py` (`OWN_PATH_FAMILIES`, like Qwen3.6-35B-A3B): setup asks
for the size and the context, downloads the GGUF from the pinned Hugging Face revision (size and SHA-256 checked),
extracts the tokenizer and the model's own chat template from the GGUF (`tools/strata_tokenizer.py`), writes
`strata-nemochonk-<size>.json` and a start script.

```bash
python3 setup.py --family nemochonk --model IQ3_S --context 8192 --yes
python3 setup.py --family nemochonk --model IQ3_S --context 8192 --host 0.0.0.0 --yes   # reachable from other devices
./setup.sh            # or the start script setup wrote; START-HERE.bat on Windows
```

Then open `http://127.0.0.1:8080/` (or `http://<this PC's IP>:8080/` with `--host 0.0.0.0`) for the web chat, or
point any OpenAI-compatible client / agent at `http://127.0.0.1:8080/v1` with model
`nemochonk-nano-95b-a7b-iq3_s` (no API key unless `--api-key` / `"api_key"` is set).  The Anthropic API is at
`/v1/messages`.

The thinking level is the model's own `reasoning_effort` (low, high or max; the template's default is high).  The
web page's Thinking buttons and the API's `reasoning_effort` use the levels the model's chat template takes; the
server reports them in `GET /health` (`efforts`) and maps a level the template does not take to the closest one it
does.  The model's chat template is the one embedded in the GGUF (Tekken v15: `[INST]`, `[MODEL_SETTINGS]`,
`[THINK]`, `[TOOL_CALLS]`), rendered by the server's Jinja renderer.

The config keys (written by setup; `strata-nemochonk-<size>.json`): `exe`, `args` (`--native MODEL --max-context N
--prefill auto --pool-workers N`, plus `--kv int8` by default (explicit `f32|fp16|int8|q4_0|k8v4` overrides it)
and `--expert-cache auto`), `cwd`, `tokenizer`,
`model_name`, `arch` (`"nemochonk"`), `log`, `port`.  The About page's engine switches are the Qwen engine's; for
`arch` `"nemochonk"` the server offers only the ones this engine reads: `--prefill` (`auto`, `auto:N`, `N`), `--kv`
`--max-context` and `--expert-cache`. The VRAM-reserve setting also works with this engine.

For a model file you already have, the same steps by hand:

```bash
python3 tools/strata_tokenizer.py --gguf "$MODEL" --out "$HOME/Strata-data/nemo" --check
# then a config like the one setup writes (exe, args with --native MODEL, tokenizer, model_name, arch "nemochonk")
python3 -m serve.server --engine strata --config strata-nemochonk-iq3_s.json --port 8080 --host 0.0.0.0
```

## Not done yet

* No look-ahead; the prompt chunk's dense and expert kernels at 8 columns are activation-traffic bound (~2-3x
  slower per byte than the single-column decode kernels).
* No multi-token verify window, no parallel slots (`--batch`), no MTP draft (`--mtp 0` only), no vision
  (`GENI` refused).
* Prompt chunk defaults to 32 tokens; explicit `--chunk N` or numeric `--prefill N` enables up to 128 rows for MMVQ. MMQ and `auto[:N]` retain the 32-row cap.
* The reference `strata nemo` keeps its own CLI (`--gpu-mib`, `--kv int8`, `--expert-profile*`).

## Native cache budget and admission

`--expert-cache auto` (or `--expert-slots auto`) sizes the per-MoE-layer GPU slots **after** allocating dense
weights and KV. `--expert-cache N` caps the slots per layer; `--vram-reserve-mib N` leaves room for other processes
(default 512 MiB), and `--expert-vram GIB` optionally caps the expert allocation. The engine clamps requested
slots to what's available. Setup defaults NemoChonk to INT8 KV; the bare native CLI retains FP32 for parity.

| KV format | Bytes/token (8 DSA layers) | MiB at 128000 tokens |
| --- | ---: | ---: |
| f32 | 20480 | 2500 |
| fp16 | 10240 | 1250 |
| int8 | 5440 | 664 |
| q4_0 | 3392 | 414 |
| k8v4 | 4416 | 539 |

These figures are KV only, not total VRAM. The cache is preallocated; host KV spill and elastic KV growth are
not implemented. For correctness, every currently routed resident expert is protected before eviction, even
when its pointer was selected by a CUDA graph before CPU routing is processed. Pending DMA admissions do not
block decode; the CPU handles misses until the GPU copy is ready. Profile preload and benchmark warmup explicitly
wait for admitted experts before timing. Slot publication verifies the layer/expert mapping and protects the pinned pointer ring from wraparound; aligned up/down data is transferred together. The server reports the allocated expert cache in MiB.
Multi-request batching, speculative decoding, larger tensor-core prompt microbatches and elastic KV require
separate parity and performance work.

### Sparse-attention regression and cache performance

Once the sequence reaches 2049 positions, DSA must select exactly 2048 positions. The radix
selector tracks the rank within each successively narrowed score prefix and bounds writes to the
ID buffer. Both the ordinary and device-position (decode graph) kernel use the same selection.
A standalone CUDA regression compares both kernels to CPU sorting, including ties, signed zero,
mixed signs and guard words around the output; it does not load model weights:

```bash
build/strata --native "$MODEL" --test-dsa-topk
```

With a STRP routing profile, `--expert-cache auto` automatically distributes the same uniform-equivalent VRAM budget across layers by marginal observed expert access count per byte. Every sampled layer retains at least half its uniform allocation and has at most twice that allocation; unsampled layers keep their uniform slots. `--expert-cache-layout uniform` restores equal per-layer capacity, and `profile` explicitly requests the adaptive layout. Fixed numeric `--expert-cache N` remains uniform. Startup logs report estimated coverage on the supplied profile, not a guarantee on unseen prompts.

On a cold prompt, the adaptive cache fills free slots in descending route frequency for the current batch, rather than first-token order. This only changes future residency; pending copies continue to use CPU experts and no in-use slot is overwritten.

The default native expert-cache policy is now `adaptive`: decay route frequencies every 64
forward passes, admit over a colder resident only with a two-hit margin, and cap evictions to
two per layer per forward pass. The previous lifetime-miss/LRU policy remains available via
`--expert-cache-policy lru` for comparison. A miss always computes the same expert on CPU
until its GPU copy is ready. Prompt CPU misses sharing an expert now use the existing HotRod
multi-column AVX2/VNNI IQ kernels in groups of up to four, retaining the original task order.

Compare both policies at the same context, KV and workers (run one at a time):

```bash
for policy in lru adaptive; do
  build/strata --native "$MODEL" --kv int8 --max-context 128000 \
    --pool-workers 9 --expert-cache-policy "$policy" --bench-warmup 128 --bench-tg 512
done
build/strata --native "$MODEL" --kv int8 --max-context 128000 \
  --pool-workers 9 --bench-pp 512 --bench-pp-varied
```

Report the timing, slot hit rate, admissions and drain time. A workload-dependent speedup is
expected, not guaranteed: this 95B/A7B model has different active weights from the Qwen A3B
families and does not yet have speculative decode; tensor-core prompt MMQ is opt-in.

### Long-context GPU attention and host memory

The native DSA path now splits attention into eight 256-cell tiles, followed by a stable
softmax merge. With 16 heads this permits up to 128 active CTAs per decode token instead of
16. The selected IDs and KV storage formats are unchanged; the floating-point reduction
order changes. The indexer uses one warp per score and batches the query projections and
causal position scans during prefill. Tensor-core MMQ is available as an opt-in backend for eligible projections.
Use `--dsa-attn legacy` to compare against the old attention reduction (both modes use
the new batched indexer).

```bash
build/strata --native "$MODEL" --test-dsa-topk
build/strata --native "$MODEL" --test-dsa-attn
for attn in legacy split; do
  build/strata --native "$MODEL" --kv int8 --max-context 128000 \
    --pool-workers 9 --dsa-attn "$attn" --bench-prefix 4096 --bench-warmup 32 --bench-tg 256
done
build/strata --native "$MODEL" --kv int8 --max-context 128000 \
  --pool-workers 9 --bench-pp 4096 --bench-pp-varied
```

`--bench-prefix` prefills a prefix before decode timing; graph counts now report the actual
short/long segment graph executables rather than the unused older pre-graph counters.

Host expert weights default to `--expert-host mmap`, backed by the OS file page cache.
On Linux, Cached and RssFile can be large even when the monitor's non-cache RAM metric is
low. Optional `--expert-host ram` copies the routed expert tensor bytes into process-owned
anonymous RAM (not pinned, not a promise of higher speed). It requires the total expert
bytes plus a 4 GiB available RAM margin and may take longer to start. Compare with mmap
using the same prefix, warm-up, cache policy and KV. The default remains mmap. No other
model's loader or server config is changed.

### Experimental 32-row / tensor-core prompt backend

The default is 32-row MMVQ (also `--prefill auto`); `--chunk 8` retains the old baseline.
Explicit `--chunk 64` and `--chunk 128` enable larger MMVQ batches, with scratch sized to the chosen
capacity before allocating the expert cache. They also reuse the existing fused Q8 hyper-connection
input blocks for the shared expert and latent projection, removing redundant quantization launches.
The existing automatic policy and MMQ ceiling are unchanged. Add `--bench-pp-profile` to sample stage timings during prompt reading (one chunk in sixteen, CUDA event elapsed stream time including host gaps; not a pure compute-only metric). GDP timing is split into the input projections, convolution, recurrence and output projection. `--gdp-prefill register` optionally normalizes keys in parallel before the sequential recurrence, and keeps each state row in registers; it preserves the original reduction and update order by construction. The exact-prefill diagnostic includes this mode, and decode continues using the legacy kernel.
`--bench-pp 4096 --bench-pp-varied` and run `--test-exact-prefill` first.
Fixed-residency parity was bitwise identical at 8, 16 and 32 rows on the IQ3_S Nano build; legacy projection and expert kernels still receive
at most eight columns and split hot experts into non-overlapping groups. Decode continues
using the original single-row path. `--prefill-kernel mmq` enables the existing HotRod
integer tensor-core MMQ for eligible dense products and grouped resident expert up/down
products at 16 or more prompt rows. Unsupported products fall back to MMVQ; CPU misses
keep the existing CPU kernels. The MMQ path uses the pointer-table kernel where available
and no over-read is required, otherwise it gathers resident expert matrices into guarded
device scratch. No weight is re-quantized.

This is experimental: MMQ activation layout and accumulation order differ from MMVQ,
so model logits need evaluation. Both MMVQ and MMQ use the same automatic cap of 32. Compare all variants before
using in the server. The MMQ scratch (allocated only on opt-in) and the larger native
prompt buffers may reduce the number of GPU expert slots.

```bash
build/strata --native "$MODEL" --max-context 4096 --kv int8 \
  --pool-workers 9 --test-prefill-parity
for cfg in mmvq:8 mmvq:32 mmq:16 mmq:32; do
  build/strata --native "$MODEL" --max-context 128000 --kv int8 \
    --pool-workers 9 --prefill-kernel "${cfg%:*}" --chunk "${cfg#*:}" \
    --bench-pp 4096 --bench-pp-varied
done
```

The parity diagnostic prints final-logit top-1, top-5 overlap, relative RMSE and cosine
similarity on the same 96-token prefix. GPU/CPU expert residency is fixed during these passes; it is a regression signal, not proof of equivalence to llama.cpp.
The benchmark prints actual dense and grouped expert MMQ product counts, so an unsupported
matrix cannot silently be mistaken for a tensor-core speedup.

### Isolating prompt precision

The 32-row MMQ path is still opt-in. To isolate which products contribute to numerical
drift, `--prefill-kernel mmq-dense` enables only dense MMQ and `--prefill-kernel mmq-expert`
enables only resident expert MMQ. Both retain the other projection class on MMVQ.
`--test-prefill-parity` now warms the expert cache once and freezes its resident set
across all variants, including an identical 8-row repeat, 16/32-row MMVQ and the three
original MMQ choices plus `mmq-iq` (dense IQ/Q8_0 only, K-quants and routed experts on MMVQ)
and `mmq-ffn` (IQ/Q8_0 dense/shared FFN up/down only, attention, routing and latent projections on MMVQ).
The latter are experimental quality/speed candidates, not accuracy guarantees. Dense-only modes allocate no expert-gather scratch.
It prints hits/misses and product counts alongside final-logit similarity.
The repeat is a determinism control, not a llama.cpp reference.

`--test-mmq-products` independently compares actual model weight matrices and
deterministic activations (32 rows), including two-expert grouped up/down products,
without recurrence or routing. It builds no GPU expert cache. The reported relative
RMSE and cosine distinguish raw matrix differences from differences amplified through
the full model. Nonfinite outputs fail; finite outputs are diagnostic, not a pass/fail
accuracy guarantee.

```bash
build/strata --native "$MODEL" --max-context 4096 --test-mmq-products
build/strata --native "$MODEL" --max-context 4096 --kv int8 --pool-workers 9 --test-prefill-parity
for mode in mmq-iq mmq-ffn; do
  build/strata --native "$MODEL" --max-context 128000 --kv int8 \
    --pool-workers 9 --prefill-kernel "$mode" --chunk 32 --bench-pp 4096 --bench-pp-varied
done
```

Prompt CPU expert misses now use a batched contiguous upload and device scatter when four or more products are missing. Smaller miss lists and the decode path retain the direct copies. This changes data transfer only, not expert selection or arithmetic.

### Tiled GDP prefill and batched DSA selection

`--gdp-prefill tiled` uses four independently owned 16-row tiles per GDP group
(96 CTAs rather than 24), keeping the original serial token recurrence and 64-lane
key/query reduction. The group RMSNorm follows in a separate kernel. Decode and
`--gdp-prefill legacy` keep the original group kernel. Tiled remains opt-in until
hardware parity is verified. DSA prefill now selects each prompt row in a single
batched launch rather than one launch per token; its causal limits and top-k tie
ordering are unchanged. The top-k regression includes a 32-row chunk crossing 2048.

`--test-exact-prefill` compares legacy 8-row MMVQ to legacy 32-row, fused 32-row,
larger 64/128-row and tiled 8/32-row MMVQ with fixed expert residency; it fails on any nonzero
final-logit difference. The larger variants require a context of at least their batch size.
It skips the experimental MMQ paths and their scratch allocation. The original
`--test-prefill-parity` still includes MMQ diagnostics.

### Model-specific sampling

The [official Mistral model card](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
recommends temperature 1.0, top-p 1.0 and min-p 0.005. The server also explicitly sets
`top_k=0` (disabled). The common 64-candidate GPU sampler is not silently used for
that setting. With no penalties and top-p 1.0, a three-kernel GPU categorical draw
uses all 262144 logits with the min-p threshold. Wider explicit top-k or nucleus
sampling and penalty windows beyond 512 use the host fallback, with the same
filter order as the common sampler. `penalty_last_n=-1` means all of the selected
penalty history (reply by default, prompt plus reply with STRATA_PENALTY_PROMPT=1).
The browser stores Nemo sampling separately and exposes min-p and top-k 0..262144.
The random draw may differ from the other models' sampler for the same seed.

```bash
build/strata --native "$MODEL" --test-nemo-sampling
build/strata --families
```
GDP Register is now the prompt default: it passed the fixed-residency exact MMVQ test and reduced measured GDP recurrence time on RTX 4060 Ti. Decode keeps the original recurrence.

### Exact prompt overlap and monitor telemetry

Automatic Nemo prefill now uses 64-token microbatches (explicit `--chunk` still overrides it), the register GDP recurrence, and fused Q8.1. Cold CPU expert jobs start on a persistent worker before resident GPU products are submitted, and join before the existing ordered merge; `--prefill-cpu-overlap off` restores the serial host submission schedule for comparison. The exact prefill test uses the non-overlapped legacy reference and checks the overlapped variants. CPU and stream times may overlap and are not additive. The other model families are unchanged.

The serve protocol reports total allocated expert slots and actual cache MiB, decode hit/lookups, and a live ready-slot residency map (including during idle). The map shows completed slots, not pending transfers. Profile weighting remains supported with `--expert-profile`.

Experimental `--prefill-kernel mmq-q8` feeds the shared MMQ kernels the same int8 operands and half-rounded Q8.1 scales as MMVQ, using the D4 activation layout for supported IQ/Q8_0 types; unsupported weights fall back to MMVQ. Unlike conventional MMQ, it does not requantize the activation with a different scale. Both dense and grouped resident expert projections are supported up to 128 prompt rows. This does **not** guarantee identical floating-point accumulation, logits, or model accuracy. It stays opt-in pending validation.

```bash
build/strata --native "$MODEL" --max-context 4096 --kv int8 --pool-workers 9 --test-exact-prefill
build/strata --native "$MODEL" --max-context 4096 --prefill-kernel mmq-q8 --test-mmq-products
build/strata --native "$MODEL" --max-context 4096 --kv int8 --pool-workers 9 --test-mmq-q8-prefill
```

### Exact-kernel candidate and decode parity

`--nemo-fast-exact on` enables a 16-row F32 projection tile with the legacy reduction tree, a one-warp-per-row fused prompt expert combine/RMSNorm/Q8.1 kernel preserving the prompt norm order, and register GDP for single-token decode. It is on by default after IQ3_S passed exact prefill and decode parity (all logits zero difference); `--nemo-fast-exact off` retains the reference launch plan. The DSA radix histogram uses warp-aggregated integer atomics on CUDA SM70+ with the same threshold/tie ordering. Profile saves now replace the previous complete file atomically.

```bash
build/strata --native "$MODEL" --max-context 4096 --kv int8 --pool-workers 9 --test-exact-prefill
build/strata --native "$MODEL" --max-context 4096 --kv int8 --pool-workers 9 --test-exact-decode
```

Decode parity replays eight single-token steps with identical fixed residency and prefix state, both before and after the DSA selection threshold when the context permits. It compares all logits at each step and recaptures CUDA graphs when changing the candidate. Test short and long decode throughput separately; GPU-only `--bench-gpu` provides the graph/matrix bandwidth breakdown. A zero-difference diagnostic is not a full llama.cpp accuracy evaluation.

### Validated IQ3_S configuration

On RTX 4060 Ti 8 GiB, with 128000 context, int8 KV, 9 CPU workers, persistent profile and 128-row batches, measured varied 4096-token prefill was 300.2 tok/s and 512-token decode after a 4096-token prefix was 56.59 tok/s (97% decode resident hits). This is a diagnostic benchmark, not an accuracy comparison to llama.cpp or a claim of 1000/80 tok/s. The new exact tests passed on this quant. Automatic prefill stays at 64 to avoid increasing VRAM scratch on smaller devices; choose 128 explicitly for this measured configuration.

```bash
python tools/nemo_rebind.py --exe build/strata --kv int8 --prefill 128 --fast-exact on --profile "$HOME/nemo/nemo.strp"
./run-nemochonk-iq3_s.sh
```

The rebind is Nemo-only and persists the explicit shared executable choice through the launcher. The server warms from an existing profile-save file on restart and writes the next complete profile atomically; a missing save file is allowed on first launch. Explicit load paths still fail if absent.

### Cold start versus real chat

On RAM-rich machines, serving now defaults to `--expert-host auto`: copy routed expert weights into anonymous RAM when MemAvailable covers their size plus 8 GiB, otherwise keep mmap. Benchmarks continue to use mmap unless requested. Explicit `--expert-host ram` retains its prior memory guard (4 GiB reserve); `--expert-host mmap` retains file-backed paging. The RTX 4060 Ti / 64 GB IQ3_S deployment can use the existing explicit RAM option without recompiling:

```bash
python tools/nemo_rebind.py --expert-host ram --profile "$HOME/nemo/nemo-web.strp" --profile-save-every 1
./run-nemochonk-iq3_s.sh
```

Wait for the host expert load to finish before sending a request. RAM placement removes cold file reads for routed experts; it does not guarantee benchmark rates for real prompts. Use a separate web profile to learn real routing instead of replacing a synthetic benchmark profile. Serving saves after the first completed request and then at the configured interval; an idle shutdown no longer overwrites a trained profile with an empty file.

### Real-request utilization and exact scheduling

Nemo keeps its native GDP/DSA arithmetic and uses shared HotRod IQ MMVQ kernels. The exact path groups compatible attention input matrices by quantization type, including prompt microbatches, and uses coalesced state I/O for the GDP register recurrence. Decode avoids writing the latent to mapped host memory for fully resident routes. CPU misses share a single Q8_K latent row per token. No expert is skipped and no sampling setting is changed.

Serving logs one `nemochonk: request pp=...` line per request with fresh/reused tokens, CPU expert time, route wait, cache hit ratios, and decode sample plus pending GPU-tail time. The last prefill GPU work is included in prefill timing. Compare real requests with the same prompt, sampling settings and warmed profile; utilization alone is not throughput. The synthetic `--bench-tg` does not include token selection.

Use `--test-exact-prefill` and `--test-exact-decode` before comparing performance. These tests verify the native baseline, not equivalence to llama.cpp.

### Real chat cache and monitor

The native serve path retains valid logits for an identical prompt, reports reused tokens via RESUME, and avoids replaying the prompt on a warm hit. Expert heat ages in token units even for batched prompts; persisted profiles retain bounded prior observations and are periodically saved during long generations. The expert map reports actual routed layers (28 on Nano), resident capacity, and the placement of nonresident experts. Decode timeline uses host timings when recording is enabled.

CPU misses use the shared persistent HotRod CPU pool by default; `--nemo-cpu-pool omp` selects the fallback and `--pool-affinity auto|p-cores|all` controls the pool affinity. Exact parity tests compare the optimized path with the fallback. Nemo's server thinking budget defaults to 4096 when not explicitly configured, and loop recovery can close the native reasoning block. Explicit server configuration is retained. Shared UI preferences no longer reset when changing model families.

Adaptive residency now rebalances between forwards, choosing the strongest missing expert against the coldest ready resident using the completed route history, even if the resident was active in the previous prompt chunk. It bounds transfers globally, and pending copies still execute on the CPU. The monitor uses actual GPU hit counts since the last snapshot (idle = none, used = active, hot = upper quartile with at least two hits). An idle snapshot may correctly show no hot or used entries. This is independent of the admission score.

A single host prompt checkpoint preserves exact GDP state and logits, while DSA KV remains append-only. Regenerating or extending the last completed prompt restores that checkpoint without reprocessing common tokens; unrelated prompts fall back to the usual reset. The exact decode test also checks checkpoint restoration and continuation. This is not a multi-conversation cache. Real-prompt throughput must still be measured on the target machine; cold prompts with no useful profile cannot start with guaranteed maximum cache hits.

### Hybrid CPU scheduling and agent correctness

Nemo uses the shared HotRod pool with physical P cores first. With the default
`--pool-affinity auto`, decode stays on P cores and prefill uses all physical
cores; `--nemo-prefill-workers N` limits the latter, and `--pool-affinity all`
allows E cores in decode. `--pool-workers` limits decode, including its host.
The CPU miss group fast path uses identical activation/quantization and rows,
but keeps the group together to avoid global barriers. Adaptive cache admissions
are rate-limited and require a larger frequency advantage; existing profiles
are still valid. No quantization or sampling changes are required.

Run `python tools/test_nemo_agent.py` for protocol regressions; with a live
server add `--url http://127.0.0.1:8080`. The optional `--reference-url` runs
the same two-turn test on an independent OpenAI-compatible server.
This supplements, rather than replaces, exact prefill/decode and external
model quality tests. Nemo's full vocabulary (262144) is used for target sampling.
No Qwen draft vocabulary is shared; this native implementation does not yet
execute Nemo MTP, and a truncated draft vocabulary would not accelerate it.

