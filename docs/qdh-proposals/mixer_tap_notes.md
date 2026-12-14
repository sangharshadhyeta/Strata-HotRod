# Mixer tap: the part of the MoE input that came from the mixing half

*14 Dec 2026. Read of branch qdh-controller, then the measurement switch `STRATA_ROUTER_TRACE_MIXPART`. Every claim is
`file:line` (READ) or marked INFERRED. Nothing was built or run: no CUDA headers on this machine, no GPU.*

## 1. How the MoE input of a layer is formed (prompt path)

Residual state: `m.R`, T x (HC x N) fp32, HC = 4 streams of N = n_embd each, row (t, c) at `R[t*D + c*N + d]` (src/prefill/prefill.cpp:1537 area
buffers; kernels.cu:160 indexing). Each layer runs two halves in one `sidx` step (prefill.cpp ~4453 `for (half = 0; half < 2)`):
half 0 = the mixing half (attention `qsa` or recurrent `gdn`), half 1 = the MoE half. Both halves have the same shape:

1. **Read** (prefill.cpp:4471-4575): `xn = norm_rs(R)` per row (t, c) with the half's `hc_*_norm.weight`; `lo = silu(xn @ W_down)`
   (`hc_*_down`, width LR); `gated = lo @ W_up` (width D = HC*N); `inj = xn @ W_inject` (width HC, `hc_*_inject`).
   The weights are fixed matrices; nothing per-token is learned.
2. **Mixed row** for half 1 (the MoE input): `mixed[t,d] = (1/HC) sum_c rs[t,c] * w[c,d] * sigmoid(gated[t,c,d]) * R[t,c,d]`
   (`gr_mix_r_kernel`, kernels.cu:160-180; `rs` = `m.grs`, `w` = `hc_ffn_norm`). It reads `R` directly, not `xn`.
   Written as `m.mixed` (fp32) and `m.mixed_bf` (act16: bf16, or FP16 when `g_act_f16`, kernels.cu:89-91, same as the existing trace).
3. **Write** of half 0's output (prefill.cpp:6545-6665): the mixing half's output row `bo` (width N, `m.bo`) is written into every stream:
   `R[t,c,d] += bo[t,d] * 2*sigmoid(inj[t,c] / HC)` (`gr_write_kernel`, kernels.cu:467). The scale is per (token, stream), computed
   from `inj` of the mixing half. The write is fused with the next norm in `gr_write_norm_rs_kernel` (kernels.cu:205) and
   `gr_hc_tok_kernel` (kernels.cu:254, host `gr_write_norm_rs_tok`). `bo` is then free: the MoE combine (prefill.cpp:6547) overwrites it for half 1.

**Options that change the path** (all READ):
- `STRATA_HC_UPMIX`: default ON since 13 Dec (prefill.cpp:468-471; the comment at ~459 still says opt-in, which is stale). Its fused kernel
  `gr_upmix` (kernels.cu ~2960-3010) forms `mixed` from `lo16` and `w_up` directly and never writes `gated` (the call sites skip
  the `gated` GEMM: prefill.cpp:4570 `if (!upmixed && bf16_proj(... m.gated ...))`).
- `STRATA_PF_HC_FOLD`: the inject of the next half is computed by the norm/write kernel into `m.inj_nx`, then swapped into `m.inj`
  (prefill.cpp:6610 and the swap after it). So after the write `m.inj` holds the NEXT half's inject, not this write's.
- `STRATA_PF_FUSED_COMBINE`: changes half 1 only: the MoE combine is formed inside the write (`cf_tok`, prefill.cpp:6610), so `m.bo` is not
  written for half 1. It does not touch half 0's write.
- `STRATA_GR_UNFUSED`: `gr_mix(m.xn, ...)` (prefill.cpp:4574) from an fp32 `xn`; the row scales are not kept in the same way (INFERRED: `gr_norm`,
  kernels.cu:2931, is the one that would fill `m.grs`).
- Layer-major (`PH_LAYER`): one `run_chunk(ci*C, PH_LAYER, l)` per layer and chunk (prefill.cpp:7354), so both halves of a layer are in
  one call; `R` is round-tripped to the host at the visit boundary, `bo`/`inj` stay on the device (INFERRED from the step bounds at
  prefill.cpp:4112-4113).
- Chunked GDN: changes only the recurrence that writes `m.y_h` (prefill.cpp:4647); the output projection `ssm_out` writes `m.bo`
  (prefill.cpp:4650). INFERRED: it does not change the write (I did not read the chunked kernel).
- Control vector: applied after half 1's write (prefill.cpp ~6670), so it is in the next layer's "before" stream.
- Looped core (`loop_on`): checkpoints `R_mprev` alias the gate buffer (prefill.cpp:2183), so `gated` is not free to reuse.

## 2. Where the mixing half's output row exists, and when it is consumed

- `bo` for half 0 is `m.bo`, which is `m.emb` (prefill.cpp:2188 `m.bo = m.emb`). It is written by `native_proj` (attention, prefill.cpp:4935) or by
  the recurrent output (prefill.cpp:4650) before the write.
- It is read by the write (prefill.cpp:6661/6665, or the fused variants) and is NOT overwritten by anything between that write and
  half 1's `gr_mix_r` (READ: the hc read of half 1 writes `lo`, `gated`, `inj`, `xn16`, `grs`, `mixed`; the MoE combine that writes
  `m.bo` is at prefill.cpp:6547, after the mixed row). So at the time of the MoE input, `bo` still holds the mixing output, INFERRED from this.
- `m.inj` for half 0 is overwritten by half 1's inject (prefill.cpp:4571) and, under HC_FOLD, swapped. So its inject is gone after the write
  unless copied before it. The scales `2*sigmoid(inj/HC)` are therefore not recoverable later from `m.inj`.
- `gated` and `grs` for half 1 are alive after `gr_mix_r`, until the next half's hc read: they are what a split needs.

## 3. Is the combine linear, what does the norm do, and the exact split

- **Linear in R for fixed scales.** For fixed `rs` and `gated`, `mixed` is a linear function of `R` (a weighted sum over streams with weights
  `rs[t,c] * w[c,d] * sigmoid(g)/HC`). So mixed = sum over the stream state of the mixing write's term plus the state before it.
- **But not linear in `bo` overall.** `rs` is the norm of the AFTER-write row, and `gated` is computed from the normed AFTER-write streams
  (xn of R_after). Both depend on `bo`. So "the part from the mixing half" is defined with those scales frozen at their actual values.
- **The norm** is per (token, stream row): `rs[t,c] = rsqrt(mean_d R[t,c,d]^2 + eps)` (gr_norm_rs_kernel kernels.cu:141; gr_write_norm_rs_kernel
  computes the same from the written row). It is a common scale across the N channels of a stream, but not across streams, so it cannot
  be factored out of the sum over c. The split uses the same `rs` for both parts.
- **Exact split (candidate i and ii, chosen ii):**
  - A(t, d) = (1/HC) sum_c rs[t,c] * w[c,d] * sigmoid(gated[t,c,d]) * 2*sigmoid(inj[t,c]/HC) * bo[t,d]   (the mixing half's share)
  - B(t, d) = mixed(t, d) - A(t, d)  (= the same sum over the stream state BEFORE the mixing write, with the same scales)
  - Candidate (i), forming the MoE input a second time from a copy of R taken before the write, costs a T x D fp32 copy per layer. Not used.
  - Candidate (ii) needs only `bo` (T x N), `inj` (T x HC), `rs`, `gated` and `w`, and is one small kernel after half 1's `gr_mix_r`.
- **Tolerance.** A and B are formed in fp32; the recorded x and A are bf16 (act16). A + B = mixed holds in exact arithmetic; the reader's
  B = x - A carries the bf16 rounding of A (about one bf16 ulp of A per element). With `STRATA_HC_UPMIX` on, `gated` is not produced
  by the fused kernel, so the share uses a separate GEMM of `gated` (see §5): a rounding-level difference from the fused kernel's own gate.

## 4. Decode path (src/core/verify.cpp), briefly (INFERRED from the calls; not implemented)

- Non-fused: `gr_write(Rt(t), bo_ + t*N, inj2_ + t*HC, ...)` (verify.cpp:4751-4771, 6327-6334), then `gr_read` (src/kernels/cuda/gr.cu:345).
- Default: `gr_read_group` (verify.cpp:4792-4815) calls `fused_gr_read_multi` with `a.apply` = the pending write, `a.bo_prev`, `a.inj_prev`,
  `a.R_out = Rt(t)` (FusedGrArgs, include/strata/kernels/fused_gr.hpp:24-50). The write is folded in place into R, and `mixed` is written
  straight out. The pre-write R is overwritten and `gated` is not materialised.
- So a decode split needs either the pre-write R (a copy before the fused read) or a change to the fused kernel's inner loop to emit the
  share. Neither is done here (the owner's rule: do not rewrite a hot kernel).

## 5. What is implemented (prompt path, measurement only, switch STRATA_ROUTER_TRACE_MIXPART=1 with the prompt trace)

- Half 0 saves `bo` and `inj` into `m.mix_bo` / `m.mix_inj` before its write (prefill.cpp, the block before `if (wnn && cv_fused)`).
- Half 1 forms the share after `gr_mix_r` / `gr_upmix` with `gr_mix_part` (kernels.cu `mix_part_kernel`, bf16 into `m.mix_part16`).
  Under the fused up projection (`upmixed`) the gate is first recomputed with the same `bf16_proj` as the unfused path, for the share only.
- Refused (one message, that layer not recorded, everything else unchanged): `loop_on` (checkpoints in the gate buffer), `gr_unfused()`,
  and a Q8_0 up-projection view (`wu == &wu_q8`, released scratch).
- The router trace (prefill.cpp ~4947-4962) writes the MIXPART record right after the prefill record of the same layer and rows, only when
  the share was formed for that layer (`m.mix_done`).
- Allocation: `m.mix_bo`, `m.mix_inj`, `m.mix_part16` are taken only when the switch is on, and counted in the bytes-needed list (prefill.cpp:3048).
- With the switch unset nothing is allocated, saved or launched, and no record is written.

## 6. Not verified

- Nothing compiled against CUDA (no headers here). The kernel body was syntax-checked with stub declarations only.
- Numerical exactness of A + B = x is not measured. It needs a run: compare x and A + B on rows of a prompt, with STRATA_HC_UPMIX=0 (the
  exact split path, no extra gate GEMM) and with it on.
- Decode is not implemented (§4).
