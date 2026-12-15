# Family shapes and synthetic-model feasibility

Status: in progress (read-only research; nothing built, run, downloaded or committed).

## Q1. Public shapes (Hugging Face config.json)

Values were read through a summarizing fetch (WebFetch returned a summary, not the raw JSON), so treat them as checked against the card, not byte-verified. Re-fetch the raw file before relying on an exact value.

| field | Qwen3-Next-80B-A3B-Instruct | Qwen4-35B-A3B (public card) | local Qwen4 GGUF (cross-check) |
|---|---|---|---|
| hidden_size | 2048 | 2048 | embedding_length 2048 |
| num_hidden_layers | 48 | 40 (+1 MTP block) | block_count 41 (blk.40 = nextn) |
| num_experts | 512 | 256 | expert_count 256 |
| num_experts_per_tok | 10 | 8 | expert_used_count 8 |
| moe_intermediate_size | 512 | 512 | expert_feed_forward_length 512 |
| shared_expert_intermediate_size | 512 | 512 | expert_shared_feed_forward_length 512 |
| num_attention_heads | 16 | 16 | head_count 16 |
| num_key_value_heads | 2 | 2 | head_count_kv 2 |
| head_dim | 256 | 256 | key_length 256 / value_length 256 |
| linear_num_value_heads | 32 | 32 | ssm.time_step_rank 32 (see note) |
| linear_num_key_heads | 16 | 16 | ssm.group_count 16 |
| linear_key_head_dim | 128 | 128 | ssm.state_size 128 |
| linear_value_head_dim | 128 | 128 | (not separate in GGUF) |
| linear_conv_kernel_dim | 4 | 4 | ssm.conv_kernel 4 |
| full_attention_interval | 4 | 4 | full_attention_interval 4 |
| MTP layers | not in fetched fields | mtp_num_hidden_layers 1 | nextn_predict_layers 1 |
| vocab_size | 151936 | 248320 | token_embd [2048, 248320] |
| hyper-connections | none | hc_count 4, hc_lowrank 256 | hyper_connection.count 4, low_rank 256 |

Sources:
- Qwen3-Next: https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct/raw/main/config.json (fetched, summarized). Its layer_types and MTP fields were not present in the fetched content.
- Qwen4-35B-A3B: https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/main/config.json (fetched, summarized; layer_types reported as 40 entries with full_attention at every 4th position, 10 full-attention layers total).
- Qwen4 card / news (secondary, search hits only, not fetched): https://sebastianraschka.com/llm-architecture-gallery/models/qwen4-35b-a3b/ and https://www.marktechpost.com/2026/12/04/alibaba-qwen4-35b-a3b-open-weight-moe-1m-context/ . These disagree on active-parameter counts, so they were not used for numbers.
- Qwen3-Next general docs (secondary): https://huggingface.co/docs/transformers/model_doc/qwen3_next

Note: the linear-attention field names in the public configs use linear_num_value_heads, which is the GDN "value head" count; the local GGUF exposes it only as ssm.time_step_rank. Treat the mapping as an inference.

## Q1b. "Qwen4 Air"

Not found. Two searches returned no Qwen4 Air model card, config, or Hugging Face repo. The only trace is a secondary news report of the string "qwen4-air" in a GitHub pull request dated 2026-12-09 (https://pasqualepillitteri.it/en/news/41236/qwen4-air-pull-request-open-computer-use). That report says no weights or sizes were published, and that OpenRouter lists only qwen4-35b-a3b and qwen4-max. No shape is given here for Air. Other Qwen4 sizes: none confirmed; one unverified September explainer lists Max, Flash, Plus and 27B (https://www.layer3labs.io/guides/qwen-4-explained), attributed to keynote reports and not to a Qwen release.

## Q2a. On-disk model files

/mnt/nvme/models/qwen38-flash-next-unsloth-v31/ (not header-read; only listed):
- UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf 10.9 MB
- UD-Q4_K_XL/...-00002-of-00004.gguf 49.7 GB
- UD-Q4_K_XL/...-00003-of-00004.gguf 32.8 GB
- UD-Q4_K_XL/...-00004-of-00004.gguf 28.8 GB
- mtp-Qwen3.8-Flash-Next-Q8_0.gguf 4.1 GB; mmproj-BF16.gguf 0.9 GB; MTP/, .cache/

/home/Projects/models/qwen4-35b-a3b-unsloth-v31/:
- UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf 24.72 GB (911 tensors, all blocks 0-40 and the big tensors)
- UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf 11.52 GB (1 tensor: per_layer_token_embd, IQ4_NL, [128, 160003584])
- MTP/, vision/ (mmproj-BF16), .cache/

Header read with the project reader tools/gguf_reader.py under /usr/bin/python3 -I (the gguf pip package is not installed; the header is parsed, weights are not read). Full dump: /tmp/geo-scripts/qwen4_shard1.txt.

Metadata (qwen4exp arch, shard 1; token arrays skipped):
- block_count 41; context_length 1048576; embedding_length 2048; head_count 16; head_count_kv 2; key/value_length 256; rope.dimension_count 64; rope.dimension_sections [11,11,10,0]; rope.freq_base 1e7
- expert_count 256; expert_used_count 8; expert_feed_forward_length 512; expert_shared_feed_forward_length 512
- nextn_predict_layers 1
- ssm: conv_kernel 4, state_size 128, group_count 16, time_step_rank 32, inner_size 4096
- attention.recurrent_layers: array of 41 bools; full_attention_interval 4
- attention.compress_ratios: array of 41 (0,0,0,4,0,0,0,4,...)
- attention.indexer: head_count 4, key_length 128, top_k 2048
- hyper_connection.count 4, low_rank 256
- ple: layers [1]; ngram_size 3; heads_per_ngram 8; conv_kernel 4; embedding_length_per_layer_input 128; head_offsets / head_vocab_sizes arrays of 16; layer_multipliers of 3
- split.no 0, split.count 2, split.tensors.count 912 (keys that must change in any cut)
- general.file_type 15

Tensor table, blk.0 (layer 0 is a recurrent/GDN layer):
- ffn_gate_inp [2048,256] F32 (router); ffn_gate_inp_shexp [2048] F32
- ffn_gate_exps [2048,512,256] Q4_K; ffn_up_exps [2048,512,256] Q4_K; ffn_down_exps [512,2048,256] Q5_K
- ffn_{gate,up,down}_shexp Q8_0 (512 width)
- hc_attn_down_inject [8192,260] Q8_0 and hc_ffn_down_inject [8192,260] Q8_0 (fused: 256 down rows + 4 inject rows, matches hc_lowrank 256 + hc_count 4)
- hc_attn_up [256,8192] Q8_0; hc_ffn_up [256,8192] Q8_0; hc_attn_norm / hc_ffn_norm [8192] F32
- attn_qkv_gate [2048,12288] Q8_0; ssm_out [4096,2048] Q8_0; ssm_beta_alpha [2048,64] Q8_0; ssm_conv1d [4,8192] F32; ssm_a, ssm_dt.bias [32] F32; ssm_norm [128] F32

Tensor table, blk.3 (full-attention layer):
- same expert and router types as blk.0; ffn_down_exps Q5_K
- attn_q [2048,8192] Q8_0; attn_k [2048,512] Q8_0; attn_v [2048,512] Q8_0; attn_output [4096,2048] Q8_0
- attn_q_norm / attn_k_norm [256] F32
- indexer.k_proj [2048,128] BF16; indexer.q_proj [2048,512] BF16; indexer.k_norm / q_norm [128] F32
- hc tensors as in blk.0

Non-block: output_hc_down [8192,256] Q8_0; output_hc_up [256,8192] Q8_0; output_hc_norm [8192] F32; output [2048,248320] Q6_K; token_embd [2048,248320] IQ4_NL

blk.40 (MTP/nextn): attn_q, attn_k, attn_v, attn_output Q5_K; attn_q_norm, attn_k_norm F32; ffn_down_exps [512,2048,256] Q5_K. No ffn_gate_exps or ffn_up_exps for blk.40 appear in shard 1 (not found; the nextn block's expert gate/up may be absent or elsewhere, not checked further).

Quant census of shard 1: Q8_0 412, F32 335, Q5_K 65, Q4_K 48, Q6_K 25, BF16 24, F16 1, IQ4_NL 1.

Byte totals across both shards (blk 0..39 experts, blk.40 nextn as a lump, PLE table):
- experts ffn_gate_exps 6.125 GiB; ffn_up_exps 6.125 GiB; ffn_down_exps 7.672 GiB (blk 0..39); per expert across the three: 1,900,544 bytes at FFN 512 (matches native_experts.txt blob_bytes; blk.0 gate 150,994,944 + up 150,994,944 + down 184,549,376 bytes divided by 256)
- blk other (non-expert, blk 0..39: router, shexp, attn/ssm, hc, indexer, norms) 1.877 GiB, about 0.047 GiB per layer
- nextn blk.40 0.553 GiB
- per_layer_token_embd (PLE, IQ4_NL) 10.729 GiB, the largest single tensor
- output 0.389 GiB; token_embd 0.266 GiB
- total 33.74 GiB

Pack tools: /mnt/nvme/qwen4-pack/ud-q4_k_xl exists (index.txt, native_experts.txt, dense.bin 1.6 GB, experts.bin 21.4 GB, experts.bin.src.json, tokenizer/); the served run uses --pack <that> --native <shard1>.

## Q2b. Tools

tools/iq_pack.py (docstring and argparse):
- Inputs: --gguf <shard 1> (every sibling shard named -0000N-of-0000M is read), optional --base (a Q2_0 pack whose dense.bin is shared), --out <pack dir> (not needed with --dry-run), flags --dry-run, --compat-bf16, --experts-bin, --skip-experts. --keep-nextn is refused (not implemented).
- Writes: native_experts.txt (layer gu_type d_type offset blob_bytes gate_off up_off down_off [shard], one line per layer, written last), index.txt (engine table; quantized dense tensors carry shape only, served natively from the GGUF via --native), dense.bin (BF16/F16/F32 tensors in the form the engine reads), conversions.json, tokenizer/ (exported with the chat template), experts.bin (optional, raw GGUF expert slices), ple_table.json when a split exists.
- Fused tensors (attn_qkv_gate, ssm_beta_alpha, hc_*_down_inject) are split by row sets derived from metadata, not typed in; the row sets must partition the tensor or the pack is refused.
- The nextn block is not packed. A synthetic GGUF would need the same metadata keys and tensor names to pass iq_pack (not tested).

tools/gguf_writer.py:
- Can write a GGUF v3 with metadata (add(key, value, type)) and tensors, but only through add_f32 (F32) and add_q2_0 (Q2_0, quantized by its own quantizer). TYPE_IDS only lists F32, F16, Q2_0; write() looks the type up there and raises for anything else.
- Raw copy of Q4_K/Q5_K/Q8_0 blocks is not supported, but the path is short: _Tensor.data is already raw bytes and write() copies it verbatim. Adding Q4_K=12, Q5_K=13, Q8_0=8, Q6_K=14, IQ4_NL=20, BF16=30 to TYPE_IDS and an add_raw(name, shape, type_name, bytes) method would make it write whole-block copies with no requantization. That is a small edit, not done here (read-only task).

## Q2c. Reference binary

No llama.cpp binary exists on this machine. Searched /home/Projects, /mnt/nvme and /usr/local for llama-cli, llama-perplexity, llama-eval-callback, llama-server, libllama.so and llama-debug: none found (only unrelated llama-eval .py files under /home/Projects/llama.cpp and qsa-review).

/mnt/nvme/ref/:
- build_cuda.log: a configure and build of the reference tree at /mnt/nvme/ref/llama-glm/build-cuda, with "src/models/qwen4exp.cpp.o" compiled (line 421). The build directory no longer exists.
- ref_run.log: CPU run stopped by hand after 2.5 TB of mmap re-reads with no output (10 GB cap too small).
- ref_run_gpu.log: an interactive llama-cli-style session (/clear, /read, /glob commands); a short thinking-style answer at 0.4 tok/s, then Exiting. This is the only completed reference output, and it is from the build that is now gone.
- hotrod-src/Strata-HotRod: docs and LICENSE only, no source.

Source: /home/Projects/Strata/third_party/llama.cpp/src/models/qwen4exp.cpp (60,259 bytes, Oct 9) exists; registered as LLM_ARCH_QWEN4EXP in src/llama-arch.cpp:43 and constructed in src/llama-model.cpp:330. So the reference graph exists as source; a binary would need a build, which was not done (task said not to build).

## Q2d. Sub-model cuts

Constraints from the types:
- K-quant rows need a multiple of 256 along the contiguous (ne0) axis; Q8_0 needs 32; F32 and BF16 have no block constraint.
- Gate and up expert tensors have ne0 = 2048 (input) and ne1 = 512 (FFN output rows). Down has ne0 = 512 (FFN input), ne1 = 2048.

Cut table:

1. Keep fewer layers (must be a multiple of full_attention_interval = 4 so the recurrent/full pattern and compress_ratios stay aligned; e.g. keep blk 0..23, full-attention at 3,7,...,23).
   - Changes: block tensors only by dropping blk.N for N >= kept count; metadata qwen4exp.block_count, attention.recurrent_layers (array), attention.compress_ratios (array), ple.layers (keep only indices below the count).
   - Byte copy: whole tensors, no requantization.
   - Feasible: yes.

2. Keep a subset of experts (e.g. 128 of 256, the first 128 or a chosen set).
   - Changes: ffn_gate_exps, ffn_up_exps, ffn_down_exps: ne2 slice, one expert blob is contiguous (1,900,544 bytes per expert at FFN 512; gate 589,824, up 589,824, down 720,896).
   - ffn_gate_inp [2048,256] F32: keep the matching rows (8192 bytes per row).
   - Metadata: expert_count.
   - Byte copy of whole expert blobs: yes, no requantization.
   - Feasible: yes.

3. Lower top-k (e.g. 6): metadata expert_used_count only. No tensor change. Feasible.

4. Smaller expert FFN.
   - 512 to 256: yes, block-aligned. gate and up keep the first 256 rows (1152 bytes per row each). down keeps the first 256 columns of each row, which is the first 176-byte Q5_K block of each 352-byte row. Same subset index for all three. Metadata expert_feed_forward_length (and expert_shared_feed_forward_length if shexp is cut too: Q8_0 512 to 256 is block-aligned).
   - 512 to 384: NOT a byte slice. 384 is not a multiple of 256, so down (Q5_K) cannot be cut without requantization.
   - Per-expert bytes at 256: about 950,272 (vs 1,900,544 at 512).

5. Smaller hc_lowrank (256 to 128).
   - hc_*_down_inject [8192,260] Q8_0: keep rows 0..127 and 256..259 (the inject rows), a whole-row copy.
   - hc_*_up [256,8192] Q8_0: keep the first 128 elements per row (4 whole 32-element blocks), block-aligned.
   - output_hc_down / output_hc_up: same treatment.
   - Metadata hyper_connection.low_rank.
   - Feasible by byte copy. It changes the hc math, so it is a shape test only.

6. Width change (n_embd 2048 to 1024 or 512): every tensor with n_embd on either axis (attn q/k/v/output, ssm, router, shexp, hc_dim = 4 x n_embd, PLE, norms, token_embd, output) needs both ends sliced. 1024 and 512 are multiples of 256 and 32, so the types allow it. Feasible structurally, but a larger rewrite with more places to get wrong, and the output is only a shape test. Not recommended for now.

7. PLE table (per_layer_token_embd, 10.73 GiB): it dominates the size of any cut. Its row count comes from ple.head_vocab_sizes (16 heads, about 10M rows each), and row slicing is byte-contiguous (128-wide IQ4_NL rows). Shrinking requires changing head_vocab_sizes and head_offsets consistently. Not checked against the engine's hash path; treat as unverified.

Rough sizes (decimal GB, from per-expert blob bytes and the byte totals above):
- Option A: 24 layers, 128 experts, FFN 512, top-6, nextn dropped. Experts 5.8 GB + dense about 1.2 GB + output/token_embd about 0.7 GB + PLE uncut 11.5 GB = about 19 GB. With PLE rows cut to about 1/100: about 8 GB.
- Option B: 24 layers, 128 experts, FFN 256, top-6, nextn dropped. Experts 2.9 GB + the rest as above = about 16 GB, or about 5 GB with the PLE cut.

Metadata keys that change for any cut: block_count, expert_count, expert_used_count, expert_feed_forward_length, expert_shared_feed_forward_length (if FFN cut), attention.recurrent_layers and compress_ratios (length), ple.layers, ple.head_offsets / head_vocab_sizes (if PLE cut), hyper_connection.low_rank (if hc cut), nextn_predict_layers (set to 0 if blk.40 dropped), and the split.* keys (single file). Unchanged: full_attention_interval, embedding_length, head counts, key/value length, ssm.*, rope.*, context_length.

## Recommended synthetic shape

24 layers (keeps full attention at blk 3,7,11,15,19,23; nextn dropped), 128 experts, top-6, expert FFN 256, n_embd 2048, hc_count 4 with hc_lowrank 256 unchanged, PLE rows cut. Roughly 5-8 GB, which fits the 10 GB cap that stopped the earlier reference run.

What it exercises:
- the recurrent/full-attention cadence (6 full-attention layers) and the GDN/ssm path at the real width and head shapes
- MoE routing with a smaller expert set and smaller top-k, with the same Q4_K/Q5_K expert kernels
- the hc fused-tensor split and the hc streams at real lowrank
- the metadata-driven loaders, with a real tensor table

What it does not exercise:
- the n_embd width, head counts, and the full 256-expert routing distribution
- the nextn/MTP path
- the PLE table at full size (only if the PLE is left uncut)
- the quality or correctness of a real model: cut weights are not trained, so a reference comparison only checks that the two implementations agree on the same cut file, not that the output is right

A reference run would need the qwen4exp llama.cpp built, which is not on disk. Building it is a separate decision.

Nothing was built, run, downloaded, committed or modified in any repo. Temporary scripts are in /tmp/geo-scripts/.
