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
