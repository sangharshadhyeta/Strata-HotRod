# Community benchmark: RTX 4060 Ti 8 GB, i5-13600K, 64 GB, Qwen4-35B-A3B GSQ-RCO IQ3_XXS with its own MTP head

Reported by [`lombalo`](https://github.com/lombalo) on [issue #16](https://github.com/sangharshadhyeta/Strata-HotRod/issues/16),
2026-12-13, as "Qwen4-35B-A3B GSQ-RCO IQ3_XXS: 114 tok/s on RTX 4060 Ti 8GB with Embedded MTP". These are the reporter's
numbers, copied as posted and **not reproduced by us on this hardware**. The report was also the first run of the ISTA-DASLab
GSQ-RCO file on this engine; the CUDA and format changes it needed (GPU kernels for the IQ2_XXS, IQ2_XS, IQ3_XXS, IQ3_S,
IQ2_S, IQ1_M and Q4_K expert formats, native BF16 attention K/V, the file's own MTP head) are now in the engine, and the
steps and measurements in this report are what we followed. Thank you.

## Hardware and software (as reported)

- NVIDIA GeForce RTX 4060 Ti 8 GB (compute capability 8.9), PCIe 4.0 x8 measured at 13.3 GB/s; driver 620.85.02, CUDA 13.5.
- Intel Core i5-13600K (AVX2, no AVX-512); 64 GB RAM (about 62 GiB available), swap off; SSD; Linux.
- Strata-HotRod `qwen4-load` at `8a06fc2e` (engine 0.1.45), built locally with the CUDA compatibility changes the report
  describes (now merged).
- ISTA-DASLab Qwen4-35B-A3B GSQ-RCO IQ3_XXS, packed with `--compat-bf16`, 262,144-token context, KV cache INT8, stand-ins and
  prefill stand-ins off, `--spec 4`. All main-model experts fit in system RAM, so no expert reads from the SSD while decoding.

## Speed (as reported)

| Metric | Without MTP | With the file's own MTP head |
|---|---:|---:|
| Decode throughput | 83.5 tok/s | 114.1 tok/s |
| Prefill throughput | 1,852 tok/s | 2,003 tok/s |
| Main-model experts cached in VRAM | 3,337 | 2,895 |
| GPU utilization | 98% | 100% |
| VRAM used | 7.8 / 8 GB | 7.8 / 8 GB |

Decode +36.65%, prefill +8.15%. With MTP, about 13% fewer main-model experts fit in VRAM, and decode still rose.

## Limits the reporter states

These are readings of the HotRod monitor during generation, not averages of a controlled benchmark, and the requests were not
necessarily identical. Not measured: the MTP draft acceptance rate, time to first token, speed at a fully filled 262K
context, numerical parity with the original GGUF, and quality benchmarks. Full-length context retrieval at 262,144 tokens is
not validated.

## What we measured on the same file afterwards (our PC, not comparable one to one)

One RTX 3060 12 GB, 31 GB RAM, NVMe, the merged engine: the 80 discovery questions 78 right (the same two as the Unsloth
UD-Q4_K_XL file), exact-regime perplexity 6.224 against 6.372 for the Unsloth file, and the draft head at 112-117 tok/s with
86-89% of drafts accepted on short structured questions; long free-form prose runs at about 75 tok/s. See
[docs/RESULTS-rco-35b-15dec.md](../../../docs/RESULTS-rco-35b-15dec.md).
