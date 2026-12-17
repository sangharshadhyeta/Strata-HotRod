# QDH phase 2, step 5 (engine milestone): where the extra row goes

Written before the code (14 Dec). All references are to the qdh-engine-m1 worktree at the time of writing.
Read by hand; nothing built or run.

## 1. What the row is

For one host layer `hl` (Qwen4 35B) and one donor layer `ql`, one fixed donor expert `e`, and a scalar weight `g`:

```
x      = host MoE input of that layer, one token, width H (the host's n_embd, 2048)
q      = (x - fwd_in_mean) @ fwd_W + fwd_out_mean          width Q (donor n_embd, 2560)   fwd_W is [H, Q]
h      = silu(q @ Wgate_e^T) * (q @ Wup_e^T)               width F (donor expert FFN, 640)
ye     = h @ Wdown_e^T                                      width Q
y      = (ye - bwd_in_mean) @ bwd_W + bwd_out_mean          width H                      bwd_W is [Q, H]
bo += g * (y - r)     (r = the host's routed part of bo; skipped entirely when g == 0). Corrected in M4 (section 6).
```

The expert part is exactly `native_expert_forward()` (src/kernels/cpu/native_expert.cpp, declared in
include/strata/kernels/cpu/native_expert.hpp, "one token through one expert": h then y). The maps are the
`fwd_*` / `bwd_*` files that tools/qdh/align.py writes (align.py:357-360, C-order float32 `.npy`), with
`fit_pair` convention `predict = (X - mx) @ W + my` (align.py:251).

## 2. Where a layer's MoE output is combined (host engine)

The Qwen4 engine has two paths. Both produce one MoE output row per token, `bo` (width N = n_embd), and both
write it into the four residual streams (HC) with the inject weights. The MoE input is `mixed` (one normed
row of width N per token, the same vector the router reads).

### 2a. Decode / verify window (graph-captured; the serving path)

`Verifier::record_window`, src/core/verify.cpp:4441 (the layer loop is inside it).

- MoE input: `mixed_ + tb*N`, the stream norm written by the FFN half's gr_read_group / gr_mix_r (verify.cpp:4679-4684,
  4818-4835 `xm = mixed_ + tb*N`). Router: verify.cpp:5679-5728 (`moe_route_window` / `moe_route` read `mixed_`).
- Shared expert: `shared_expert_multi(...)` writes `shared_` (verify.cpp:5937-5944); its scalar gate is `sh_g_`
  (verify.cpp:5698-5700 when fused). The shared row is NOT added to bo separately: it is an input to the combine.
- Routed experts: `parts_` / `parts_out` (verify.cpp:6010-6044 copies, moe_hit_add 6052, 6161).
- **Combine (the output row `bo_`):**
  - gated shared (STRATA_LFUSE): verify.cpp:6253 `native_moe_combine_multi_hits_gated(... bo_ + tb*N ...)`
  - hits added (143-amdk): verify.cpp:6266 `native_moe_combine_multi_hits_added`
  - multi-row: verify.cpp:6272 `native_moe_combine_multi`
  - single row: verify.cpp:6280 / 6282 / 6288 (`native_moe_combine` / `moe_combine` / `moe_combine_parts`)
  - kernels: src/kernels/cuda/native_moe.cu:40-120 (`combine`), 215-281 (wrappers); the arithmetic in
    include/strata/kernels/moe_combine.cuh (`combine4`, GATED / SEED_PRODUCT orders).
- After the combine: `bo_` is consumed by the stream write `gr_write[_multi](Rt, bo_ + tb*N, inj2_ + tb*HC, ...)` at
  verify.cpp:6327-6338 (and by `cvec_apply(..., bo_ + tb*N, ...)` at 6338). Inside the window these are launches
  only; nothing reads bo_ on the host.
- The window is captured by `record_window` and replayed; issue #31 / docs/SPEC-capture.md: no CUDA call that
  needs a host round trip and no host call inside a window.

Consequence: a donor row computed on the CPU needs `x` (device `mixed_`) on the host and `bo_` back on the device
between the combine (6266-6288) and the stream write (6327). That is a host sync inside the window, so the decode
window cannot take the CPU version. A GPU version is three GEMV-class launches plus the expert (see section 4).

### 2b. Prompt (prefill) path (not the graph window)

`Prefill::run_impl`, src/prefill/prefill.cpp:3421 (the MoE is in the per-layer, per-half loop).

- MoE input: `m.mixed` (T x N float; the router reads it at prefill.cpp:5183-5184 `quantize_act(m.mixed, ...)`,
  and the shared expert reads `m.mixed_h` / `m.mixed_bf` at 5105-5114).
- Shared expert output: `m.sgate`, `m.sup`, `m.sg` (5104-5121).
- **Combine (output `m.bo`, T x N):**
  - peer (multi-GPU): prefill.cpp:6445 / 6447 (`moe_combine_peer16` / `moe_combine_peer`)
  - FUSED_COMBINE (opt-in, STRATA_PF_FUSED_COMBINE, prefill.cpp:514): combine is formed by the stream write,
    `bo` never written (prefill.cpp:6448-6451, `combine_pend`)
  - default: prefill.cpp:6453 `moe_combine(m.Dm, slot_dev, m.w, m.shared, m.sg, m.bo, T, m.cs, row_sd, K, N)`
  - deferred combine when the write is not fused: prefill.cpp:6513-6516
- After the combine: `m.bo` is read by the HC write `gr_write` / `gr_write_norm_rs_tok` (prefill.cpp:6529, 6551,
  6573, 6624-6628).
- Synchronisation: the prompt path is not a captured window. A host copy of `m.mixed` and a host add into `m.bo`
  would be correct here (it is what STRATA_DBG_NAN does at prefill.cpp:6455-6470 with cudaStreamSynchronize).

## 3. Where the row can be added without touching a hot kernel

- `bo` gets `+= g * (y - r)` AFTER the combine (M4: r = the routed part, re-formed by a second combine with a zero shared row) and BEFORE the stream write, on the same stream. This is the same place
  the shared expert's row lands (it is part of the combine), so the fused top-8 combine kernels are untouched.
- Decode (window): the row must be a device-side add. Simplest device form: one elementwise kernel
  `bo[t][i] += g * y[t][i]`, after the combine launch and before `gr_write*`, with `y` produced by device GEMVs
  from `mixed_`. Not built here.
- Prompt: the CPU form is possible (copy `m.mixed` to host, compute, copy the row back, add). Not wired here.

## 4. Hook list (as wired in step M4, prompt path; decode still open)

1. Load: lazily, at the first prompt that reaches an MoE block (`Prefill::run_impl`, prefill.cpp, the
   `qdh_prompt_state()` block after the STRATA_DBG_NAN block). The spec is read once from `STRATA_QDH_ROW`
   (`qdh_spec_path()`, a function-static). Not in session.cpp: the host width `N` is known only in run_impl.
2. Prompt hook: prefill.cpp, MoE block (`else` of the `half == 0` branches: MoE runs for half 1 of every layer),
   after the non-fused combine (`moe_combine(... m.bo ...)`, about line 6480) and before the `ph(PT_OTHER)` /
   stream write. Only for `l == host_layer` and `weight != 0`. It runs `qdh_prompt_apply`: the routed part is
   re-formed by one `moe_combine(m.Dm, m.slot_dev, m.w, zero, zero, routed, ...)` (zero shared row, same `row_sd`),
   then host copies of `m.mixed`, `routed`, `m.bo`, `QdhRow::apply_corrected` per token, and the sum back into
   `m.bo`. Host copies are allowed here: the prompt path is not a captured window.
3. Refusals (message on stderr, row off for the process, the rest runs unchanged): the layer's combine is
   pending (`combine_pend`, i.e. `STRATA_PF_FUSED_COMBINE`, where `bo` is formed by the write), a multi-GPU peer
   (`peer_now` or `core::peer_portable()`), the loop adapter (`loop_on`), latent experts (`latent`).
4. Decode window (not built): the same arithmetic needs a device launch inside the captured window after the
   combine (verify.cpp, see section 2a), with the routed part from a second combine into a scratch row, and the
   maps and expert uploaded once. No host call inside the window (issue #31).

## 5. What the reading established (for the report)

- Host MoE output is one vector per token (`bo`, width N); the 4 HC streams see it only through the inject weights
  in `gr_write` (verify.cpp:6327-6338, prefill.cpp:6529-6628). So adding `g*y` to `bo` is the same as the shared
  expert contribution to the streams: a row of the MoE output, not a stream operation.
- The donor expert format: its native pack (`native_experts.txt` v4, /mnt/nvme/strata-data/packs/q4kxl) gives per
  layer `gu_type dt offset blob_bytes gate_off up_off down_off shard`; each role's tensor is in its GGUF shard,
  expert e at `role_off + e * role_bytes` (the same reading as tools/qdh/expert_probe.py:Pack.expert). The blob
  the CPU kernels use is [gate | up | down] contiguous (native_fmt: up_off = gu_row*n_ff, down_off = 2*up_off).
- `expert_layout_load` (src/kernels/cpu/expert_layout.cpp:388) is a process-wide singleton for the host's pack.
  A donor reader must not call it (it would replace the host's layout). The new loader parses the same file itself.
- `native_fmt` / `native_expert_forward` take geometry as arguments (no 2560/640 constants at the call).
- Dims: donor n_embd and n_ff come from the spec; the loader checks that `native_fmt().bytes` equals the pack's
  `blob_bytes` column, so a wrong spec fails loudly.

## 6. M4 review (14 Dec, second agent): what was checked, what changed

Checked by reading (line numbers as of faadcf287 + this step):
- The MoE input is `m.mixed` (float T x N). It is written in every FFN-read branch (`gr_upmix`, `gr_mix`, `gr_mix_r`,
  prefill.cpp ~4540-4570), so it holds the router's input when the combine runs.
- The combine's output `m.bo` is `moe_combine(...)` (prefill.cpp ~6453 in the old numbering). It is
  `shared * sigmoid(sg) + sum_k w_k * Dm[slot_k]` (include/strata/prefill/kernels.hpp:146-148), so the routed part
  is NOT stored separately. The routed part is re-formed with a zero shared row and the same `row_sd`.
- Expert addressing: expert e of role r sits at `gguf_off[3l+r] + e * per[r]`, with `per = {up_off, up_off,
  bytes - down_off}` (src/core/expert_source.cpp:1556, 1608, 8541). `tools/qdh/expert_probe.py` (`Pack.expert`)
  reads the same way.
- native_experts.txt columns: `layer gu dt off blob gate_off up_off down_off shard` (expert_layout.cpp:469-530).
  The shard column is one name, or `gate,up,down` (v4). An EMPTY field means the `--native` shard. The row reader
  refuses an empty field loudly; expert_probe.py has no such case either.
- The header: `# strata native experts vN ... (n_expert N)`. `kExpertLayoutVersion` is 7 (expert_layout.hpp:119). v5
  is refused by the engine, a version above 7 is refused, v6/v7 are latent (`expert_embd`, `model_embd`). The row
  reader now checks all of these and the expert count against the spec.
- `native_fmt` / `native_expert_forward` signatures match the calls in row.cpp (native_expert.hpp).
- The MTP drafter has its own expert file and its own layout (`NativeExpertLayout`, iq_kernels.hpp:44), and it
  checks the file's width against the target's. The row reader follows the same shape with its own parser.

Corrected or added in M4:
- The row is `bo += g * (y - routed)`, not `bo += g * y`. The simpler variant would double-count the routed
  experts at g = 1 (the host's routed part stays in `bo`), so it was not implemented.
- The loader refuses `weight` outside [0, 1] (METHOD section 1).
- The reference `tools/qdh/row_ref.py` had a self-test that called an undefined `load_spec` (the draft defined
  `read_spec`). It now runs.
- Not verified here: the decode-path line numbers in section 2a (verify.cpp), which were only read by the
  previous agent.

Still open (for the owner's build and tests):
- The prompt hook is not compiled (prefill.cpp needs CUDA headers, not present in this sandbox).
- Nothing was run on the GPU. The four M4 tests in METHOD section M4 are the owner's.
