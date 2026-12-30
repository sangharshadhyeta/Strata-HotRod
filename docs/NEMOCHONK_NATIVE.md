# Experimental HotRod Nano decoder

This branch starts from HotRod main ac67d5ca. It has no NCX submodule or NCX executable dependency.
Enable STRATA_NEMOCHONK to build the decoder into the regular CUDA strata target.
The explicit nemo subcommand avoids Qwen's geometry, three-matrix experts and tokenizer.
The ordinary server and --families remain unchanged until model and protocol parity are verified.

## First run (Linux x86-64, AVX2, CUDA)

Use a separate worktree. Point HOTROD_ROOT at the original checkout containing third_party/llama.cpp.
The script defaults to SM 89 and four build jobs. Override CUDA_ARCH and JOBS as needed.
The script refuses to fetch missing ggml sources. The regular HotRod CUDA target needs its own build.

```bash
export MODEL="$HOME/nemo/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf"
bash tools/build_nemo_native.sh "$MODEL"
build-hotrod-nano/strata nemo "$MODEL" --tokens 1 --predict 1 --pool-workers 8
build-hotrod-nano/strata nemo "$MODEL" --tokens 1 --predict 1 --pool-workers 8 --gpu-mib 4096
```

Compare the printed top five logits and IDs on a fixed prefix before trying chat.
CPU uses HotRod AVX2 IQ rows with Q8_K activations. CUDA uses HotRod IQ MMVQ
with Q8_1 activations. Expect numerical differences. Report any divergent first-token results.
For a single user message, use a local converted Nano Tekken directory (vocab.json,
merges.txt, token_type.json and tokenizer.json) and Python with regex installed.

```bash
python3 tools/nemo_native.py "$MODEL" 'What is 27 + 19?' \
  --exe build-hotrod-nano/strata --tokenizer /path/to/tokenizer-dir \
  --gpu-mib 4096 --kv int8 --predict 64 --trace
```

--gpu-mib bounds the resident weight bytes, excluding runtime and scratch. Default 0 uses CPU.
Placement is static, first use until full. --expert-profile-save NEW_FILE writes a Nano
40x512 STRP v1 profile. --expert-profile FILE stages ranked expert matrices first on CUDA.
--pool-workers sets OpenMP threads. --kv int8 stores block-scaled K/V on the host,
with FP32 index keys. Default f32 keeps all cache elements in FP32.
--max-context limits input plus decode positions. Large prompts can exceed OS argv limits.

## Validation scope

```bash
cmake -S . -B build-ref -DSTRATA_NEMO_REFERENCE_ONLY=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-ref -j4
python3 tools/check_nemo_native.py build-ref/nemo-reference "$MODEL"
```

The CPU test uses the real IQ3_S header and creates a temporary sparse GGUF on a
sparse-capable filesystem. It verifies a synthetic identity residual path, BF16 embedding,
Q4_K head, greedy EOS, logits, routing counts and truncation rejection.
It does not establish real checkpoint correctness. The GPU host code was compiled
against CUDA 12.9 headers. Full CUDA link and execution, model outputs, long-context
index selection and throughput remain unverified.

The reference loop uses serial token processing, host GDP, DSA, routing and residuals,
and synchronous device transfers. It is intended for correctness work and is expected
to be slow. No batched prefill, adaptive eviction, predictive prefetch, CUDA graphs,
MTP, DFlash, LoRA, vision, HTTP service, tool parser or concurrent slots yet.
Do not use the NCX JSON config with this command.
