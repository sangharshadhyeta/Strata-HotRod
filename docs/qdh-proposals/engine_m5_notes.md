# QDH phase 2, M5/M6: the row on the decode path (notes written before the code, 14 Dec)

Read by hand in qdh-row-device (based on qdh-engine-m1 4f11190b1). Nothing built or run. Line numbers are to the
current tree; they replace the decode-path numbers of engine_m1_notes.md section 2a, which were not checked.

## 1. The model to copy: subfit_apply (include/strata/kernels/subfit_apply.hpp, src/kernels/cuda/subfit_apply.cu)

- Tables: `subfit_tables_alloc` (subfit_apply.cu, after `alloc_table` / `fill_table`) allocates the device tables once
  (LUT, A, B, c, resid, nfit); the big ones go to pinned host memory (mapped, device pointer taken). Writes between
  windows are cudaMemcpy calls (`Verifier::subfit_tables_sync`, verify.cpp:3253).
- Launch: verify.cpp:6220-6240, inside the group lambda `post` (verify.cpp:5982), after `parts_` is ready and BEFORE
  the combine (the apply rewrites parts; the combine reads them). One launch per layer and group, whenever
  `sub_on_ && sub_tab_.lut != nullptr`. Made unconditionally when the mode is on, so the window graph is captured once.
  The layer is selected only by pointer offsets (`lut + l*NE*NE`, `A + l*r*N`) and by the device count `nfit[l]`
  read in the kernel: a layer with nothing fitted is a device no-op.
- Graph validity: the kernel reads everything through device pointers fixed at capture; values change between windows
  by cudaMemcpy into the same buffers. The kernel also consumes (resets) `orig` / `flag` per row, so the next window
  starts clean.
- Null discipline: `subfit_apply` returns without launching when any pointer is null (subfit_apply.cu, first `if`).
  The decode window's `SubfitRoute` is all-null when off (verify.cpp:3211-3236).

## 2. The decode combine (Verifier::record_window, src/core/verify.cpp:4441)

Per group, `post(sidx, grp)` (verify.cpp:5982). Variants that write `bo_`, in the order they are tested:

| # | variant | condition | call | lines |
|---|---|---|---|---|
| a | gated (STRATA_LFUSE) | `sg_gated_[grp]` (set at 5948 when `sg_ready`) | `native_moe_combine_multi_hits_gated(parts_out, w, shared, sh_g_+tb, bo, ...)` | 6251-6253 |
| b | hits added | `hits_in_combine` (6157-6158: fuse_hits_on, dec_batch, n>1, n<=8, !sub_on_, !shd_on_, !sg_gated_, native combine, supported) | `native_moe_combine_multi_hits_added(parts_+tb*K*N, hit_out, p_dst, p_counts+1, w, shared, bo, ...)` | 6256-6266 |
| c | multi-row | `dec_batch && !g_no_combine_multi && n > 1 && native_moe_combine_enabled()` | `native_moe_combine_multi(parts_+tb*K*N, w, shared, bo, ...)` | 6269-6272 |
| d | per row, learner tap | `learn` (lrn_gate_) | `native_moe_combine` / `moe_combine` per row | 6276-6285 |
| e | per row, default | otherwise (n == 1, or multi disabled) | `moe_combine_parts(g,l,K,mb,parts,bo,cs,err)`, `mb.shared = shared_+t*N` | 6286-6288 |

Which runs on Qwen4 decode by default: `fuse_hits_on()` (verify.cpp:876) decides b. With the MTP drafter the window has
n > 1 rows, so b when fuse_hits_on is on and no subfit/shadow learner is on, else c; a only with LFUSE; d only with the
stand-in learner tap; e for single-row windows. NOT VERIFIED: the default value of fuse_hits_on (read, not built).

Before the combine, the hit rows are either added into parts (`moe_hit_add`, verify.cpp:6161, when not
hits_in_combine) or passed separately to variant b (`hit_out`, `p_dst`, `p_counts+1`). So for c, d, e the parts already
hold the hit rows.

Consumers of bo_ after the combine: `remote_opt_->combine` (verify.cpp:~6290, the row refuses when remote_opt_ is set),
`stage_mark`, the debug sums (~6292), and the loop / stream write (`gr_write_multi` / `gr_write` / `cvec_apply`,
~6296-6330).

## 3. Is the routed part of bo_ available? (for bo += g * (y - routed))

No. bo_ holds shared + routed + hits together, so the routed part has to be re-formed. By one extra combine call into a
scratch row `routed_` [max_t][N], with the same parts / weights / hit arguments and a ZERO shared row (`zero_`, [N]
floats, zeroed once):

- a: `native_moe_combine_multi_hits_gated(hits=parts_out, w, zero_, sh_g_+tb, routed_, ...)`. Valid if the kernel reads
  its hits only (to confirm by reading native_moe.cu:40-120; not done in this step).
- b: `native_moe_combine_multi_hits_added(parts_+tb*K*N, hit_out, p_dst, p_counts+1, w, zero_, routed_, ...)` with
  reuse_map / reuse_rec null (refuse when lp_reuse_fused). Valid if the kernel does not write parts or hit_out (to confirm).
- c: `native_moe_combine_multi(parts_, w, zero_, routed_, ...)`. Valid.
- d / e: the per-row call with `shared = zero_`, `bo = routed_`. Valid (same function).

Cost: one extra combine launch per window on the hooked layer only (none when off). The simpler bo - shared_contribution
was NOT taken: it is not the routed part exactly (fp rounding) and needs the shared gate.

Then `bo_ += g[t] * (y_back - routed_)` (section 5 of the kernel plan), placed between the combine chain and
`remote_opt_` (refuse `remote_opt_` for that layer). The stream write reads the updated bo_.

## 4. The trigger's input (M6): native_router.cu route_resident_warp

- Signature: native_router.cu:510-521. Per row t: `l = logits + t*ne`, `id = ids + t*K`.
- Per-pick gap: `gap = l[e] - bv` at native_router.cu:706, where bv is the best candidate score (stand-in search,
  ~668-690). It is computed ONLY for picks that are not resident (the rank loop, `if (have(e)) continue`, ~696-ff).
  Resident picks have no gap. So the spec's "sum over ALL picks of w*max(gap,0)" is not what the kernel has.
- What exists: the sum over MOVED picks, `add_shift = w * max(gap,0) * pf` (native_router.cu:784), added to
  `row_shift[t]` (785, lane 0) and to `shift_acc` (786).
- row_shift is summed over ALL layers of the stage: `row_shift_` (verify.hpp:1186) is T floats per stage, allocated at
  verify.cpp:3904 and zeroed per window at verify.cpp:9163. A per-LAYER row risk does not exist today.
- margin_out (native_router.cu:541-556, layers 0-3, min'd into margin_out[row_base+t] = top-1 minus top-2 over all 512
  experts) has no caller that passes an array: verify.cpp never sets `margin_out`; the only use is the plumbing at
  native_router.cu:1587 and 2100. So it is not a usable signal today.
- Cheapest exact definition for M6 (taken): the moved-picks risk of the HOOKED layer. The router writes it at the add_shift
  site (native_router.cu:785 neighbour, lane 0) into a per-layer float array, zeroed per window. It is a new defaulted
  argument of route_resident_warp (nullptr = no write), so the other callers do not change. The spec's all-picks sum needs
  gap for resident picks too (one more reduction at the rank loop: a real cost in the hot kernel): not done here.

## 5. The stand-in outcome (owner brief, 0c): where a row application would be recorded

The row is a new outcome of the stand-in rule. Each place a stand-in is recorded today, and what a row application
would take there:

| record site | today | what the row would take | status |
|---|---|---|---|
| per-row replaced-pick list `mev->e[row][q]` = MaskEv {layer, expert, w*gap, pack}: native_router.cu:787-790 (route_resident_warp) and 1285-1287 (mask warp) | every pick move (stand-in or mask), read by the mask learner and the budget/risk counters | a row application is not a pick move: the pick stays exact. Recording it needs a new kind in mask_ev_pack (a format change of the pack bits) | HOOK (owner: pack bit for "donor") |
| stand-in learner record `lrn_rec[t*4..]` = (layer, rank, true expert, stand-in), first stand-in only: native_router.cu:805-809 | first stand-in of the row, read by the pair fit as a (true, stand-in) pair | a row is per layer, not per pick. It could fill the record with rank = K and stand-in = -2 (sentinel), but the pair fit reads it as a pair and would have to skip it | HOOK (pair fit change) |
| subfit sample taps: `write_stand_in` (verify.cpp:2941-2942), `g_sub_learn->add_sample` (2945-2947), `subfit_shadow_collect` (2948) | (x, y_s, y_e) of each stand-in, between windows | the donor's (x, y_donor, y_host) is the same kind of sample; needs a new tag in the STSB file (subfit_samples) = a new record kind | HOOK (format change: owner decides) |
| detail counters: `detail[r]`, `detail[10..13]`, `detail[33+r]` (native_router.cu:644-660), and bstats | per pick | a per-window count of applied rows | CHEAP, not implemented here: a counter in the qdh block (section 6), printed in the request line. Adding a slot to detail would need its allocation size checked (not done) |
| mask_risk_line() (verify.cpp:11537) and the subfit log line (verify.cpp:3337-3340) | request log lines | "qdh row: applied X of Y rows" | DONE in this step (section 6 of the report) |
| mask learner harm table and budget search | learn from mev | they learn pick moves; a row changes the layer output | HOOK: needs the donor's own harm (M7), not a new learner |

Rule kept: no new learner and no new file format. The only new device state is the per-layer risk array of section 4,
the row's weight array, and the row counters.

## 6. What this step implements (as written, not built)

- Done: the device kernel `qdh_row_apply` (src/kernels/cuda/qdh_row_apply.cu, header include/strata/kernels/qdh_row_apply.hpp);
  the dense expert and maps dequantised on the host by QdhRow (row.cpp, ggml to_float) and uploaded once by DecodeRow
  (src/qdh/row_decode.cpp, include/strata/qdh/row_decode.hpp); the decode hook in Verifier::post (verify.cpp, after the combine
  chain, before remote_opt_) covering combine variants a-e of section 2; the open at Verifier::run / run_slot_rows (host, before
  capture); the request line; two switch rows (serve/engine_switches.py); CMake entries.
- Counters: device uint32[2] (rows applied, rows seen), read between windows by DecodeRow::report().
- Hook only (not implemented): the per-layer risk array written by route_resident_warp at native_router.cu:784-785 and the
  trigger that sets g from it. STRATA_QDH_TRIGGER is refused with a message until that exists. Section 5's record sites stay hooks.
- Not decided: the all-picks risk (needs gap for resident picks) - section 4.

## Row v2 (branch qdh-row2, 14 Dec): spec keys, counters, memory, what is not verified

Built and run: nothing (no build, no engine run, no GPU). The tests run here: `tools/qdh/row_ref.py --selftest` (synthetic pack,
synthetic GGUF shards, router, profile, low-rank and dump checks).

**Spec keys** (`key value`, `#` comments; relative paths from the spec's directory).
- Host and donor: `host_layer`, `donor_layer`, `weight` (g in [0, 1]), `donor_pack` (native_experts.txt), `donor_shard_dir`
  (the GGUF shards the pack names; default `donor_pack`).
- Widths, expert count, layer count and router come from the donor's GGUF (the engine's `geometry_from_gguf`, and the tensor
  `blk.<donor_layer>.ffn_gate_inp.weight`). `donor_n_embd`, `donor_n_ff`, `donor_n_expert` are optional checks only.
- Fixed mode: `donor_expert E` (one expert, weight 1, no router). Router mode: `donor_top_n N` (1..donor top-k) with
  `donor_experts <list>` or `donor_resident M` + `donor_profile <STRP file>` (the first M experts of `donor_layer` in rank order).
  The two modes are exclusive. `donor_renorm 0|1`, default 0: 0 keeps the softmax weights over all donor experts; 1 divides the
  picks' weights by their sum (clamped at 2^-14), which is the rule the engine's own router applies (`router_top10.cu`). The
  engine's router always renormalises; the default 0 is the spec's choice and stays a flag.
- Maps: `fwd_W` (dense [H, Q]) or `fwd_U` [H, r] + `fwd_V` [r, Q] + `fwd_rank r`; `bwd_W` [Q, H] or `bwd_U` [Q, r] + `bwd_V`
  [r, H] + `bwd_rank r`; the means `fwd_in_mean`, `fwd_out_mean`, `bwd_in_mean`, `bwd_out_mean` (always).
- `dump_rows N` (default 16): how many rows of the layer the dump keeps (used with `STRATA_QDH_ROW_DUMP`).

**Counters** (the request line, "strata qdh row: ..."): rows applied (g != 0) of rows seen (every window row of the hooked layer);
in router mode also donor picks made (rows x top_n) and picks missed (a pick outside the candidate set: weight 0, nothing read).
The prompt prints picks and misses so far.

**The dump** (`STRATA_QDH_ROW_DUMP=<path>`): the prompt writes `<path>`, the decode path `<path>.decode`; both in the layout of
`write_dump_file` (row.hpp). Check: `tools/qdh/row_ref.py check --dump <file> --spec <spec>`.

**Device memory** (decode row; printed as "device memory X MB" in the "decode row on layer" line). With C candidates, F donor
FFN width, Q donor width, H host width, NE donor experts, K picks (top_n in router mode, else 1), r the map ranks, T window rows:
- experts: 6 * C * F * Q bytes (fp16: gate, up, down);
- router (router mode): 2 * NE * Q bytes, and 4 * T * NE for the logits;
- maps: dense 2 * H * Q (fwd) and 2 * Q * H (bwd); low rank 2 * (H + Q) * r each; means 4 * (H + Q) each;
- scratch: 4 * T * (2H + Q + r + K * F + Q) plus the picks (4 + 4) * T * K, the slots 4 * T, the counters 16, the routed and zero rows
  (already counted in 2H). With the dump: 4 * slots * (3H + 2K) + 4.
Example of the order of magnitude: C = 64 candidates with F = 640, Q = 2560 is 6 * 64 * 640 * 2560 bytes, about 600 MiB of fp16 experts.

**Kernel** (src/kernels/cuda/qdh_row_apply.cu): one launch per stage, each with many blocks (output columns of a map, experts'
rows, picks, window rows); a row with g == 0 returns in every stage before any work. The launches are unconditional when the row
is on, so the captured graph replays with any g. Existing kernel reuse: `native_expert_grouped` (iq_kernels.hpp) computes
routed experts from the native blobs but takes q8_1 activations and group tables for a whole window; using it would need a q8_1
quantisation of q and the entry tables. Not done (could not be verified without a build); the candidates are fp16 dense.

**What could not be verified here (for the owner's build and tests):**
- Nothing compiled. The C++ (row.cpp, row_decode.cpp, qdh_row_apply.cu, prefill.cpp hook, verify.cpp print line) was read, not built.
- The device arithmetic (fp16 weights, fp32 sums, a serial thread-0 selection per row for the picks) against row_ref.py: needs a GPU
  run of the weight-1 check with `row_ref.py check`.
- The engine's router gating for the donor family: read from `router_top10.cu` (softmax over all experts, the first top-k,
  renormalised with the 2^-14 clamp). The host reference follows the same order; no donor model was loaded.
- The GGUF reads: the donor's metadata through `geometry_from_gguf`, and the router tensor through `GgufModel::find` /
  `tensor_data` (its type through ggml `to_float`). Not run on a real donor file.
- The STRP profile reader (`read_expert_profile`) is the engine's; the ranks are the file's order.
- Low-rank maps: the host and device paths compute U then V in fp32 (device: fp16 factors); the rank-3 check in row_ref.py is
  a synthetic case, no real map was fitted at a rank.
- Timing: no measurement. The kernel is written for occupancy (many blocks), not tuned: the gate/up reads are strided by Q per
  thread, and the picks' selection is one thread per row.

**Blockers for the exchanged-roles run** (QFN host + 35B donor, or the reverse), from reading the code:
- `geometry_from_gguf` (family_layout.hpp) sets `n_layers = block_count - n_mtp_layers` for both families (checked by reading,
  line 81). The row checks `donor_layer < n_layers` and then needs the pack's line for that layer: no blocker found here.
- `read_geometry` (gguf_reader.hpp, qwen4exp): missing keys keep `kCompiledGeometry`, which are one model's constants. A donor GGUF
  that omits `expert_feed_forward_length` or `expert_count` is read with those constants, not refused. Not changed here (the
  engine's reader), flagged for the owner.
- The native pack header must carry `(n_expert N)`; a pack without it skips the header check (the GGUF count is used).
- Four residual streams and the draft-head block are not used by the row (it works on the MoE input and output of one layer).
- `tools/qdh/row_ref.py` `donor_dims` reads `<arch>.block_count`, `embedding_length`, `expert_feed_forward_length`,
  `expert_count`, `expert_used_count` under the file's own architecture key: not the engine's geometry reader, so a donor whose
  keys differ in the Python side would fail there and not in the engine.

**Literal sizes and model names:** the code has none (grepped the diff for 2048, 2560, 512, 640, 256, 40, 48, qfn, qwen4, 35b).
The engine's `read_geometry` defaults (`kCompiledGeometry`) are outside this diff and remain.
