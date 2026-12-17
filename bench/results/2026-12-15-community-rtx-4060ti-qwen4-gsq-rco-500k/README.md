# Community benchmark: RTX 4060 Ti 8 GB, i5-13600K, 64 GB, Qwen4-35B-A3B GSQ-RCO IQ3_XXS, 500K context, MTP

Reported by [`lombalo`](https://github.com/lombalo) on [issue #23](https://github.com/sangharshadhyeta/Strata-HotRod/issues/23),
2026-12-15, as "Qwen4-35B-A3B on RTX 4060 Ti 8GB - 500K Context, MTP & ~100 tok/s". These are the reporter's numbers, copied
as posted and **not reproduced by us on this hardware**. It follows their earlier report on [issue #16](https://github.com/sangharshadhyeta/Strata-HotRod/issues/16)
([2026-12-13-community-rtx-4060ti-qwen4-gsq-rco](../2026-12-13-community-rtx-4060ti-qwen4-gsq-rco/)). The engine version was not stated.
Thank you.

## Hardware and configuration (as reported)

- NVIDIA RTX 4060 Ti 8 GB, PCIe Gen 4 x8, CUDA 13.5; Intel Core i5-13600K; 64 GB RAM.
- Strata-HotRod; Qwen4-35B-A3B GSQ-RCO IQ3_XXS; MTP on; vision on (CPU encoder); configured context 500,000 tokens.
- Sampling: temperature 1.0, top-p 0.95, top-k 20, min-p 0.0.

## Prompt processing (as reported)

| Input tokens | Time | Approx. prefill speed |
|---:|---:|---:|
| 314,478 | 209 s | ~1,505 tok/s |
| 363,107 | 189 s | ~1,921 tok/s |

The largest observed input was 365,180 tokens (73.0% of the configured context). It was processed using the cached prefix of the
earlier prompt, and its remaining prompt-reading stage took about 1 second: it shows that size works, not a fresh 365K prefill.

## Generation (as reported; 42 successful generations, 69,111 tokens)

| Metric | Result |
|---|---:|
| Average speed (arithmetic mean) | 98.4 tok/s |
| Median | 97.8 tok/s |
| Weighted aggregate | 99.9 tok/s |
| Peak | 117.9 tok/s |
| Lowest successful | 83.7 tok/s |

Four generations exceeded 5,000 output tokens (33,584 tokens in total): average 100.8 tok/s, range 96.5-104.2 tok/s; the longest
was 11,287 tokens in 108 s (104.2 tok/s).

## Expert cache and memory (as reported)

Expert data loaded: 11.28 GiB at 9.88 GiB/s (about 4 s). GPU expert cache: 2,852 experts (3.09 GiB). The four generations over
5K output tokens averaged a cache hit rate of about 87.4%.

## Limits the reporter states

- 11 further attempts ended with `finish_reason=length` while still thinking; they are excluded from the generation figures.
- No MTP-off baseline was collected in this run.
- The prefix cache helped later large prompts.
- Not measured: draft acceptance rate, time to first token, quality, numerical parity with the original GGUF.
