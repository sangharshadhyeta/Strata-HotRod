# Community benchmark: RTX 3060 12 GB, Ryzen 5 5600, 64 GB, speed and coding/agent quality

Reported by `tikhomirov` on [issue #14](https://github.com/sangharshadhyeta/Strata-HotRod/issues/14), 2026-11-30, with
a follow-up comment correcting and extending the first post. These are the reporter's measurements from their own harness
(not `./bench.sh`), copied as posted and **not reproduced by us**.

## Hardware and software (as reported)

- RTX 3060 12 GB, 170 W, driver 580.178.04, PCIe Gen4 x16; desktop session left running (about 2.0-2.1 GiB of VRAM).
- Ryzen 5 5600; 64 GB DDR4 (4 x 16 GB) at 3334 MT/s. Ubuntu 26.04, CUDA 12.0.
- Strata-HotRod source `6cd16415` (engine 0.1.45).
- Qwen3.8-Flash-Next GSQ-RCO IQ3_S, PLE shard and MTP pack, 131,072 context.
- The follow-up mentions that a cold read of this pack goes through an HDD symlink.

## Settings of the speed preset (as reported)

`--expert-cache auto --prefill auto:16384 --spec 4 --spec-min-p 0.5 --max-context 131072 --kv int8 --mmap-experts
--kv-resident 32768 --resident-budget-gib 32 --vram-reserve-mib 1000`, in a scope with `MemoryMax=40G` and no swap.
Environment: `STRATA_ROUTE_RESIDENT=1e30`, `STRATA_ROUTE_RESIDENT_RANKS=3-9`, `STRATA_ROUTE_RESIDENT_EDGE=1`,
`STRATA_SWAP2_MAX=2`, `STRATA_SWAP2_GAP=1`, `STRATA_KV_GROW_INIT=4096`, `STRATA_LA_LEARN=1`.

## Speed (decode tok/s)

| Mode | Conditions | tok/s |
|---|---|---|
| Exact (route settings unset) | short code, reasoning, story and 8K | about 17-23 |
| Stand-ins on | freer VRAM, about 1,900 cached experts | short about 48-53; 8K about 42-44 (not reproduced later) |
| Stand-ins on | desktop running, about 1,442-1,585 cached experts | short about 45-49; 8K about 31-39 |

## Coding and agent quality (stand-ins on in both Flash-Next runs)

10 tasks, 2 attempts each. "Lite": `--resident-budget-gib 8`, 32 GB RAM, `MemoryMax=20G` (25 Nov, 1,619 cached experts).
"Speed": the preset above, 64 GB RAM, `MemoryMax=40G` (30 Nov, 1,714 cached experts). Reference: Qwen3.6-35B-A3B
UD-Q4_K_XL on llama.cpp-moe.

| | Flash-Next lite | Flash-Next speed | Qwen3.6 |
|---|---:|---:|---:|
| Code (of 50) | 42.5 | 20.0 | 48.6 |
| Agent (of 50) | 50.0 | 39.9 | 42.6 |
| Total (of 100) | 92.5 | 59.9 | 91.2 |
| Weighted generation tok/s | 31.2 | 42.5 | 51.6 |

Per-task results, sampling settings and seeds are in the issue.

## Limitations (stated by the reporter)

The two Flash-Next runs differ in RAM, memory limit and resident budget. The speed run reached its 40 GB limit and the
engine gave back RAM-tier experts 56 times. 20 attempts per run is a small sample. No causal link between these settings
and answer quality is shown. We intend to test the quality gap ourselves.
