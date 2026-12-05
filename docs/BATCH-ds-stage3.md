# `--batch` stage 3 on the DeepSeek engine: one combined pass over the slots' rows

Status: design, then the implementation in small commits behind `STRATA_BATCH_COMBINED=1` (default off: the stage-2 turn-taking
path is unchanged). Nothing here has been run on the GPU; the live tests are listed at the end.

## What Qwen does (reference: `/home/Projects/Strata-edge0-merge`, `3fa0dce5f`)

* `src/program/generate.cpp` `batch_step` (~13009-13240): "one batch window over the active slots only (row t is the t-th active
  slot)". One row per decoding slot goes through every layer together; the router and the expert groups take the rows of all slots.
* The verifier (`src/core/verify.cpp`) samples row by row with that slot's own sampling (`slot_sp_`, `sample_rows` ~7288; the
  penalties are zeroed there, see the handover). The per-slot draft rows (`--batch-mtp`) are opt-in.
* Per-slot state is what the verifier keeps per slot: the K/V rings and the compressor groups are per slot, the routing and the
  experts are shared (the same weights whoever asks).

## What DeepSeek does now (stage 2)

* `Impl::step` is one conversation: `forward()` (`src/dsv41/ds4_model.cu` ~16009) feeds T rows of the **selected** state through
  `forward_serial` (~16123): `layer(l, 0, p0, T, wplan)` per layer, then `head_rows_dev` (~15984) for the last `n_logits` rows.
* `select_slot` (~1444) swaps the state pointers of every layer (`Layer::win`, `c_kv`, `c_score`, `Src::ckv`, `ik`) and the host
  state, after `cudaStreamSynchronize` on every device stream.
* Each slot decodes one token per window; `batch_window` (`src/dsv41/ds4_main.cpp`) calls `m.step` for each slot in turn.

## The per-row inputs that differ between slots

| Input | Where it lives | Per slot? | How the combined pass handles it |
|---|---|---|---|
| position `p0` (rope, ring index, compressor group, `lim`) | `conv.pos`; passed as `p0` to `layer` | yes | attention runs per slot with its own `p0` (T=1 per call) |
| K/V ring `Layer::win` (window of 128) and compressed K/V `Src::ckv`, index keys `ik` | the state, swapped by `select_slot` | yes | attention runs per slot after `select_slot(slot)` |
| compressor partial groups `c_kv`, `c_score`, `cur_topk_n`, `cur_cand_n` | the state | yes | `plan_window(p0, 1, plan, sync)` per slot, before its layers |
| residual stream `h` and the MoE pre-mix `pre` carried layer to layer | `Dev::h`, `Dev::pre` (one window) | per row | kept per row in `bh_res` / `bpre` between layers; copied into `h` / `pre` row 0 for a slot's attention |
| Engram rows (`eg_win[li]`, `eg_issue` / `eg_finish`) | per layer, one window | per row | issued per (layer, slot) right before that slot's attention |
| tokens and checkpoints `conv.toks`, `ctoks`, `slot_held`, rollback ring | the state | yes | updated per slot in the prologue / at the end |
| stand-in flags `Standin::used[t]`, `risk[t]` | device, indexed by row `t` | per row | not in v1: the combined pass is refused when stand-ins are on (see below) |
| flip re-check (`step`, ~14145-14290) | per token, re-runs one row exactly | per slot | not in v1 (same reason) |
| router non-finite flag | engine-wide | shared | read after the pass; a flag ends every slot in the pass (said in the log) |
| sampler counter, seed, temperature | `BSlot` | per slot | `sample(..., row)` on that slot's logit row |

## What is shared, and what is per slot

* Shared (one pass over the weights per layer for all rows): the MoE half of each layer, `layer_ffn`: `hc_mix`, the pre-norm, the
  router (`gemv_f32` + `route`), the shared expert and the routed experts (VRAM rows and the CPU lane), the combine, `hc_post`.
  This is where the speed is: an expert read once per layer serves both slots' rows when they pick it.
* Per slot (a loop, one state at a time): the attention half, `layer_attn` (the dense projections, the compression, the indexer, the
  sparse attention and `wo`). Its weight reads are not shared in v1.
* The head (`head_rows_dev`) runs once over the `n` rows; each slot samples its own row.

## The window plan

* `plan_window` assigns routing sequence numbers for the async MoE path (`wp.seq`) and carries `cur_topk_n` / `cur_cand_n` per state.
  A combined pass uses the synchronous MoE path (`wp.async = false`, the path prompts take for `T > 1`): `plan_window(p0, 1, plan, true)`
  for each slot's attention and a plan with `async = false`, `par = false`, `vl = 0` for the shared MoE (no sequence numbers).
* The synchronous path routes on the device (`route`), copies the picks to the host and runs the experts from the host lists; it is the
  same router. The async and sync paths may differ in the bits of the expert sums: a combined answer is compared with a solo answer
  run on the same path (see the live tests).

## Refused in v1 (stated at start, exit 2)

* `STRATA_BATCH_COMBINED=1` with the decode stand-ins on (`STRATA_STANDIN`): the flip re-check and the per-row stand-in flags are
  per token (`step`, `Standin::used[t]`). A combined re-check would have to re-run each slot's row alone after the pass; that is the
  next step, not v1.
* Any learner (refused already by `refused_env`), rollback (refused), the drafter (not loaded), more than one GPU (refused already).

## Commits (each compiles; the non-combined path is unchanged)

1. `layer` split into `layer_attn` (attention, through `prof_mark(d, 1)`) and `layer_ffn` (the MoE half); `layer` calls both. Pure split.
2. `plan_window(..., sync)`, `Dev::bh_res` / `bh_att` / `bpre` (allocated only with `--batch`), `sample(..., row)`. No behaviour change.
3. `Impl::step_rows(states, tokens, n)`: the combined pass (prologue per slot, embedding of the `n` rows, layer loop, head, epilogue),
   and `Model::step_rows`; not called yet.
4. `batch_window` uses `step_rows` when `STRATA_BATCH_COMBINED=1` and at least two slots decode; the start refuses it with the
   stand-ins on. Sampling per row.

## Bug found in the first live test of `de2cdf8df` (fixed in the next commit)

The FFN's pre-norm reads `d.a_pre` (`layer_ffn`: `hc_pre_norm(d.h, d.a_pre, l.ffn_norm, ...)`), a per-row buffer that the attention
writes. The combined pass runs the attention once per slot, so after the loop `d.a_pre` held only the last slot's row 0. Slot 0's
shared FFN therefore used slot 1's attention pre-mix (its answer reads fine but differs from alone), and slot 1's row 1 used a stale
value (garbage from some token on, and no EOS, so it also ran to the length limit, which adds to the wall time). Fix: each slot's
`a_pre` row is saved right after its attention (`Dev::bapre`) and all rows are restored before the shared FFN. Every other row-indexed
buffer the FFN reads is written by the FFN itself for the window's rows (`x`, `mix`, `f_pre`, `f_post`, `f_comb`, `pre` at the end),
or is per slot inside the attention (`a_post`, `a_comb`, `pre` at its start).

Slowdown (118 s together against ~50 s each alone): the shared FFN does the expert work once per layer for both rows (`st.experts`
counts `T * k_exp` once per layer), so the expert reads are shared. What costs time is the synchronous MoE path the combined window
takes (host-side picks, no async mailbox overlap, which the solo decode has) and the per-slot attention between two `select_slot`
calls, each of which synchronises every device stream: about 2 syncs per layer per window. The shared work does not pay for them, so
the pair is slower than two solo runs. Also, the garbage slot ran to the length limit (above). Not yet measured on the card.

## Qwen's structure, and the rule for this pass

Qwen (`src/core/verify.cpp`, `Verifier::run_slot_rows` ~7138, read in `/home/Projects/Strata-edge0-chunk`): the rows of a window are
contiguous per slot (`rows[t]` is the slot of row t; `stage_batch` writes the commit map per slot), one recorded graph per row layout
(`exec_bm_[bkey(rows, S, 0)]`), one pass over the layers for all rows (the experts are the shared part; the pool serves the CPU lane once
per layer for all rows), each row reads and writes its own slot's caches through the slot table, the per-row sampling (`sample_rows`,
each slot's `slot_sp_`), and a per-slot commit (`h_commitb_`: the kept prefix of each slot's rows). No global "current" slot exists in
that pass.

DeepSeek follows the same rule: **no code path inside a multi-slot window may use a single current conversation.** The live state
(`state_now`, the plain members) is the state the prologue and the epilogue of a window select, for their host bookkeeping only; the
layer pass reads and writes each row's buffers through its own state's accessors. Where a buffer is per state, the accessor is the
state's own entry (the live pointer when the state is live, its `_other` entry otherwise: `swap_state` keeps exactly that layout).

### Per-buffer binding (the list the layer pass uses)

| Buffer | Owner | Bound by (accessor) | Used in | Written in the pass |
|---|---|---|---|---|
| `conv` (pos, toks, ctoks, slot_held) | state | `conv_of(s)` | prologue (toks, ctoks, emb row), epilogue (pos), Engram ids (`eg_issue` takes the row's `ctoks`) | per row |
| `Layer::win` (ring, 128 rows) | state, per layer | `win_of(l, s)` | `ring_to_ext`, `ext_to_ring`, `ring_in` dump | per row, at its position |
| `Layer::c_kv`, `c_score` (compressor groups) | state, per layer | `c_kv_of(l, s)`, `c_score_of(l, s)` | `compress_win` | per row |
| `Src::ckv[dev]` (compressed K/V rows) | state, per source | `ckv_of(sr, dev, s)` | `Finish` writes of new group rows, `sparse_attn` (`ckv`) | per row |
| `Src::ik[dev]` (index keys) | state, per source | `ik_of(ks, dev, s)` | `Finish` writes, `index_score` | per row |
| `cur_topk_n`, `cur_cand_n` (the carried counts) | state | the plan (`plan_window` on the state, in the prologue) | `wp.topk`, `wp.cand` of the row's attention | per row, in the prologue |
| `eg_win[l.eg]` (Engram batch of one layer) | row x layer, host reads | issued right before the row's attention, consumed in it | `eg_finish`, Engram gate | per row; the host buffer `h_eg` is shared, so the row's device copies must finish before the next row's issue (a stream sync at Engram layers only) |
| `h_ckv`, `h_ik`, `ev_*`, `x_stage` (host and event staging) | shared scratch | per window | `replicate` (single GPU: nothing to copy), remote hand-off (off with one GPU) | shared; not per state |
| `d.h`, `d.pre`, `d.x`, `d.ext`, `d.q`, `d.topk`, `d.cand`, scratch of `layer_attn` | row scratch | copied in from the row's carry (`bh_res[i]`, `bpre[i]`) into row 0 | the row's attention | per row, then copied out to `bh_att[i]`, `bapre[i]` |
| `bh_res`, `bh_att`, `bpre`, `bapre` | the window's per-row carry | row i | between the rows' attention and the shared FFN | per row |
| `d.a_pre` (attention pre-mix; the FFN's pre-norm reads it per row) | row | `bapre[i]` saved after the row's attention, restored for the FFN | `layer_ffn` (`hc_pre_norm`) | per row |
| `d.logits` row i | the window's head output | row i = slot i | `sample(..., row = i)` | the head, once for all rows |
| stand-in flags `used[t]`, `risk[t]` | window row t | row t of the shared FFN | the re-check (`recheck_rows`) | the route kernel, per row |
| experts, router, CPU lane, shared expert, combine, `hc_post` of the FFN | shared on purpose | the FFN's rows | `layer_ffn` (one pass for n rows) | once per layer |

What the prologue and epilogue still do with `select_slot`: the plan (`plan_window` writes the state's carried counts) and the position.
These are per-slot host steps before and after the layer pass, not part of it. The pass itself selects nothing.

## Stand-ins in the combined window (per-row re-check)

`recheck_rows` (`ds4_model.cu`) runs after the window's head. The per-row flags `used[t]` and `risk[t]` are reset before the pass
(`cudaMemsetAsync` over the kWin flags, as `forward` does) and written by the shared FFN's route for row t. For each row that took
stand-ins: the top-two gap of its logits against `fr_k x risk` (the rule of `step()`); a close call (or a stop id on top) is run again
alone and exactly, at its own position, with `standin_bypass`. Row 0 is kept aside in the scratch row `kWin - 1` while another row is
run again, so the window's logits are not overwritten. The tuner gets one budget for the window (set before the pass) and each row's
report (`end_token`), the same as `step()` writes per token. Not trained in a combined window (they need T == 1): the stand-in pair
learner, the mask learner and the look-ahead learner (the last one's `la_win` is T == 1). A slot with its own `standin_floor` /
`standin_mult` is stepped alone (its strictness is set for its own step only).

## Live tests (to run on the card, `--batch 2`, `--no-expert-cache`, greedy, same prompts)

* With `STRATA_BATCH_COMBINED` unset: byte-identical output to the stage-2 build for the same two requests (both slots, interleaved).
* With `STRATA_BATCH_COMBINED=1`: each slot's answer equals its solo answer on the same MoE path (`STRATA_BATCH_COMBINED=1` with the
  second slot empty). Compare tokens, not timing, first.
* Then the speed: total tok/s of two slots decoding together, combined vs stage 2, on the same prompts; the expert reads per layer
  (the `disk_mb` field of `STAT`) should fall when the two slots share experts.
