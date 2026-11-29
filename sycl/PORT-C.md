# The SYCL engine, option C: shared host code instead of hand copies

Branch `sycl-c` (Strata-HotRod). Goal: Intel GPUs get the engine's current features. Until now `sycl/src` held hand
copies of 76 host files (dpct output plus hand fixes, synced 22 Oct 2026, commit 2eb34c23d), so nothing done in `src/`
since then reached the SYCL build. Option C (chosen 27 Nov) shares the real host files the way upstream's Metal engine
does (`metal/include/metal_compat`): a compat layer provides the CUDA runtime host API over SYCL, the real files compile
unchanged, and the Intel-specific behaviour lives in the real files under `STRATA_GPU_SYCL`.

Nothing here has run on an Intel GPU: this machine has none. Every step is compiled with oneAPI 2026.2 (icpx); running
it is the testers' part (issue #7).

## How the port is put together

- `sycl/include/sycl_compat/`: the CUDA runtime host API over SYCL; the real host files compile against it unchanged.
- Real headers carry the SYCL-only members under `STRATA_GPU_SYCL` (CUDA and HIP see no change).
- `sycl/src/prefill/prefill.cpp` and `sycl/src/program/generate.cpp` are GENERATED: our real file plus numbered Intel
  pieces (`sycl/tools/rebuild_prefill.py`, `rebuild_generate.py`).  Rerun them after our files change; never edit the
  outputs.
- `sycl/src/core/verify.cpp`: the Intel copy with our changes merged in.
- `sycl/src/kernels/**.dp.cpp`: the Intel kernel copies with our `.cu` changes merged in (SYCLomatic 21, then
  `tools/s3_migrate.py`, `s3_merge2.py`, and by hand where they collided).

## State (28 Nov)

The engine builds and links with oneAPI 2026.2.

In the port: the engine's host features (stand-ins, look-ahead learner, K/V streaming, masking, RAM tier and
read-ahead, the stand-in / sub-fit / latent / layer learners, MTP, prompt cache), `--stream-experts` with the pinned
host mirror (`STRATA_MIRROR_MIB`, `STRATA_LEND_MIRROR`), split headroom, refuse_exit, `STRATA_USAGE_DUMP`,
`STRATA_DBG_DRAFT`, the grouped-XMX prompt paths (`STRATA_PF_XMX=1/2`), the short first chunk
(`STRATA_PREFILL_FIRST`, default 256 when the cache holds every expert), the setup timers.

Opt-in on Intel until measured there: `STRATA_SYCL_SPLIT_OVERLAP=1` (the overlapped layer split; refused on Arc
A-series, and its hand-off wait has no timeout), `STRATA_MMVQ_IL=1`, `STRATA_SELECT_SIMT=1|2`, `STRATA_EXPDEC=1`, `STRATA_HC_Q8=1` and `STRATA_HC_REQ8=1` (the Q8
hyper-connection reads), `STRATA_STAGER_BATCH=N` (batched prompt reads; 1 by default).

Not in the port (the default path is used instead):

- the Q8 read's automatic switch-on for a Q8_0 file: the BF16 read is the default (opt in, below)
- the persistent hyper-connection kernel is an AMD-only path
- NVIDIA hardware paths: the TF32 selection scorer, the mma prompt attention (the XMX port runs instead), PDL, the
  Turing / Pascal / Volta kernels, `STRATA_HC_UPMIX`, the fused GR read's QFUSE
- GPU-clock timings: Intel has no device clock here, so the stage stamps use a host clock and the look-ahead learner's
  own kernel timing reads 0

Known, not fixed (in the Intel copy before this work, read not run): `fused_gr_read_multi`'s chunked fallback (only
with `STRATA_GR_DOWN_SLICED=0` and `STRATA_GR_DOWN_DIRECT=0` on a card whose local memory holds fewer than the window's
tokens) writes its partials by the chunk's token index and reads them by the window's.

The first run on an Intel card (an Arc Pro B50, issue #7) was of commit 352ce51c. It found three faults, fixed after
it: the GDN commit kernel built a `sycl::stream` that a recorded graph rejects; the prompt-tail refill could move an
expert with no mirror copy out of VRAM under `STRATA_VERIFY_NO_HOST` (non-finite logits); `strata-sycl.sh` dropped
`=0` switches. The fixes have not run on an Intel card.

Added after that run, also not yet run on an Intel card:

- setup writes the stand-ins, quality swaps and learned look-ahead for Qwen3.8-Flash-Next IQ3_S
  (`sycl/setup_intel.py`, `hotrod_intel`); `"STRATA_ROUTE_RESIDENT": "0"` turns the stand-ins off
- learning under `STRATA_VERIFY_NO_HOST`: with device-side usage counts (`STRATA_ROUTE_RESIDENT_COUNT=1`) and RAM for a
  mirror of every expert, the adaptive tier stays on; `STRATA_SYCL_MIRROR_ALL=0` gives the old behaviour
- upstream PR #6566, the Battlemage prompt kernels for the GDN layers (`sycl/src/prefill/bmg_gdn_*`,
  `STRATA_SYCL_GDN_PREFILL_REG_QK=0` for the previous recurrence kernel)

## Contributing (pull requests against `sycl-c` are welcome)

- `sycl/src/prefill/prefill.cpp` and `sycl/src/program/generate.cpp` are generated. Change the generator
  (`sycl/tools/rebuild_prefill.py`, `rebuild_generate.py`), rerun it, and commit both.
- The CUDA and HIP engines must not change behaviour: Intel-only code goes under `sycl/` or `STRATA_GPU_SYCL`.
- One change per pull request, with the card, the model file, prompt and decode tokens/s before and after, and whether
  the answers to a few checkable questions were right.

Added by the prompt-reading port (docs/INTEL-PROMPT-PORT.md), compiled (the `strata` target links), not run on an Intel GPU:

- prompt attention on the int8 DPAS (ESIMD), Battlemage, default on (`STRATA_PROMPT_ATTN_ESIMD=0` off; build option `STRATA_SYCL_I8_ESIMD`)
- lane-cell score phase for prompt batches, Battlemage default (`STRATA_ATTN_LANECELL=0/1`)
- QSA block scores as oneMKL GEMM tiles from 2048 blocks, Battlemage default (`STRATA_SELECT_GEMM=0/1`, `STRATA_SELECT_GEMM_MIN`)
- per-cell prompt attention fallback, Battlemage default (`STRATA_ATTN_PERCELL=0/1`)
- `STRATA_INTEL_GEN=battlemage|alchemist|unknown`, Xe3 taken as Battlemage
- the fused int8 DPAS expert products, auto on Battlemage (`STRATA_PREFILL_MMQ=0` off); runs in the streamed XMX=2 walk only
- a GPU wait on the host that runs out fails its window instead of using stale expert rows (always on)

Open work:

- upstream PR #6567 (needs a sycl-tla checkout; IQ2 gate/up only) and the rest are listed in docs/INTEL-PROMPT-PORT.md as not ported
- measuring the stand-ins and the learning on Intel; the opt-in switches above
