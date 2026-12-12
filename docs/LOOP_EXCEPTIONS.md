# Loop exceptions: where pass 2 is a separate case

Read-only survey of branch qwen-own (uncommitted work present; nothing was changed, built, run or committed).
Line numbers are for the working tree as read on 2026-12-12. Other agents are editing
src/core/verify.cpp, src/prefill/prefill.cpp and src/program/generate.cpp, so the numbers may move.

## Terms used below

- **visit**: one step of the schedule `build_loop_schedule` (include/strata/kernels/loop_adapter.hpp, src/kernels/cuda/loop_adapter.cu:1423).
  A visit is a pair (layer, pass). With no loop there is one visit per layer. With T passes the core
  layers [core_start, core_end) get T visits each, and the rest get one.
- **carve-out**: a memory partition, allocation, size term or branch that exists only because a loop is
  loaded (owner rule of the second message). Each one needs a design where pass 2 is more visits drawn
  from the same pool, sized by the visit count, or a written justification of the smallest data that
  cannot be an ordinary visit's state.
- Classes used in "Why": (a) true correctness need, (b) missing generalisation (nobody wrote the pass-2 case),
  (c) leftover from the borrowed adapter's design that own mode does not need.

## Carve-outs to remove

Each row is a size term, allocation, or pass-specific branch that exists only because a loop is loaded.
The write-up for each is in the exception list (E-numbers) below.

| # | file:line | what it is | replacement design (visit-sized) |
|---|---|---|---|
| C1 | src/core/session.cpp:66-68 (`session_bytes`), 101-107 (`session_init`) | `extra_q` / `extra_g` from `loop_extra_*_slots` added to the QSA and GDN allocation counts | count the visits of each state kind from the same schedule (`build_loop_schedule` entries with `qsa_slot >= 0` / `gdn_slot >= 0`); the size is the number of entries, not an `extra` term |
| C2 | src/core/conversation_state.cpp:137-138, 142-143 | `x_gdn` / `x_qsa` extra terms in the bounds check and the z.gdn scaling | same helper as C1 |
| C3 | src/kernels/cuda/loop_adapter.cu:1401-1420, include/strata/kernels/loop_adapter.hpp:135-136 | `loop_extra_gdn_slots` / `loop_extra_qsa_slots`: the functions that produce the extra terms | delete; replace by one visit counter `visit_count_state(kind, lo, hi)` derived from the schedule |
| C4 | src/core/verify.cpp:2559-2560 (`Verifier::init`) | `nG` / `nQ` include `loop_extra_*_slots` | `nG` / `nQ` = visit counts from C3 |
| C5 | src/core/verify.cpp:2683-2688 | `if (loaded())` block: `R_anchor_`, `R_mprev_`, `R_m0_`, `ab_alpha_`, `ab_beta_` | residual checkpoints stay (E9, a genuine need, smallest form); `ab_alpha_/ab_beta_` only when a GDN A/B LoRA exists (c) |
| C6 | src/core/verify.cpp:2425-2448 (alloc), 1407-1438 (free), 1186-1212 (suberr report) | `lp_orig_`, `lp_sub_`, `lp_cnt_`, `lp_rec_`, `lp_reuse_`, `lp_enc_`: the pass-1 record, a separate allocation path with its own free path | keep the data (E8: the reuse rule needs each core layer's pass-1 result), but allocate it as one per-core-layer table in the standard window carve, with one sizing function |
| C7 | src/core/verify.cpp:3016-3035 | `loop_dplan_`, `skip_`, `slot_off_d_` allocated only for the loop's later-pass device plan | part of E7: one device-plan decision for every visit; the `skip_` buffer is then the normal one |
| C8 | src/core/verify.cpp:2316, 3056-3074; src/kernels/cuda/native_router.cu:2776, 2848, 2909 | `la_loop_set_pairs`: the learner's (source layer, dist) pair table has one entry per physical layer, and pairs that cross a pass are switched off (`pair_ok` = 0) | pair table keyed by visit (visits x dists), so pass-2 pairs learn (E5) |
| C9 | src/core/verify.cpp:4388, 5737, 8565; verify.cpp:3076-3083 (`loop_slot_counting_on`, `loop_counts_step`) | expert-slot demand counted only on pass 0 unless STRATA_LOOP_SLOTS=1 | count every visit; the STRATA_LOOP_SLOTS switch goes once it is measured (E11) |
| C10 | src/prefill/prefill.cpp:1721-1729 (`carve`) | `m.R_anchor`, `m.R_mprev`, `m.R_m0` taken from the chunk's arena only when loaded | keep the two checkpoints (E9); R_m0 only with cd (as now) |
| C11 | src/prefill/prefill.cpp:2411-2413 (`per = 3`) | a looped run carries three residuals per token in the chunk sizing | `per` = 1 + number of checkpoint buffers actually taken (C10), from the same take list |
| C12 | src/prefill/prefill.cpp:2565-2573 (ring count `f()` calls for R_anchor, R_mprev, R_m0) | the same three residuals counted apart from `f(T*D)` | the count comes from the take list (C10); one code path |
| C13 | src/prefill/prefill.cpp:1017-1030 (`struct LoopRec`), 1833-1834 and 2607-2608 (record loan), 3500-3502 (`m.lrec.ensure`) | the pass-1 record of the prompt path, borrowed from the prompt loan | per-chunk record sized by visits of core layers; the loan takes it like any other buffer (E17) |
| C14 | src/prefill/prefill.cpp:3150-3151, 5810-5820, 6049-6051, 6119-6121 | layer-major host copies of `anchor` and `mprev` (n x D floats each, pinned) and their RAM admission term | host checkpoint buffers sized from the number of checkpoints x tokens, in the same host pool as R (E16) |
| C15 | src/prefill/prefill.cpp:4299-4330 | prompt-side pass policy: `lp_first` / `lp_later` / `lp_type` branches, `lp_pick` setup | one policy table per visit, shared with decode (E10) |
| C16 | src/core/verify.cpp:9410-9476 (`loop_type`, `prefill_loop_type`) and prefill mapping 6->2, 7->5 | the prompt reads with a different loop type than decode | one type for both (E17), or a typed per-visit policy |

Not carve-outs (checked, kept as they are):
- `loop_adapter_replicate` (generate.cpp:5128) and `loop_mib` (generate.cpp:5421-5425): the adapter's weights, one copy per device. They are weights, not pass-2 state.
- `SessionLoopScratch` (generate.cpp:8312-8320, session.cpp:548-600): it is NOT loop-specific. It holds the pool staging and the `y_miss` buffer for every token, loop or not. Only the name suggests otherwise. No change needed beyond an optional rename.
- verify.cpp:1034 (`n_layers * passes * 2 * kStagePerLayer` event pool): already sized by visits. It is the model for C1-C4.
- The LoRA lookups `lora(pass, layer, target)` (verify.cpp:3554-3697, prefill.cpp:3934-4349) and the kernels in loop_adapter.cu take `pass` as an index. They are already visit-indexed. No change.
- Own-mode (`--loop-adapter own`) has no per-mode branch in verify.cpp or prefill.cpp: `loop_own()` is used only inside loop_adapter.cu (lines 1368, 1374, 1394). Every exception below applies to own mode too.

## Exceptions

Each entry: **Where**, **What**, **Why** (class), **Break if removed**, **Fix that keeps it ON**, **Cost and measure**, **Deps and files**.

### Decode (src/core/verify.cpp)

#### E1. Batched GDN and QSA commit off with a loop
- **Where**: verify.cpp:5280 `commit_batch_eff = commit_batch && !loop_adapter().loaded()`; used at 5282, 5301 (QSA batched).
- **What**: `gdn_commit_layers` runs one launch over the stage's GDN layers, indexed `gdn_index` (qkv_L_, h_L_, gate_L_, beta_L_ strides; state `ss.gdn_state + (gdn_index - gdn_ord0) * gdn_floats`). The loop turns the whole batched commit off, so every commit is per layer.
- **Why**: (a) in part. The per-layer staging of the window is indexed by the layer's ordinal, so a layer visited twice would overwrite its own staging. (b) for the rest: nobody indexed the staging by visit.
- **Break if removed**: pass 1 and pass 2 of the same GDN layer write the same staging rows and the same state slot. The commit of pass 1 would be applied to the state that pass 2 reads, and the wrong gate/beta/qkv rows would be committed. Correctness breaks silently.
- **Fix**: index the staging by visit ordinal (the GDN slot ordinal from the schedule, C3), which is already contiguous per pass (`build_loop_schedule` assigns extras contiguously). Pass `n_gdn_visits` to `gdn_commit_layers`, not `n_gdn`. The QSA part needs the same change to `il` (the per-layer list). Staging size = visits x MT x C (C4 gives the count).
- **Cost and measure**: decode tok/s gained is the commit launches saved: about 2 launches per layer visit (the GDN and the QSA batch). Guess: small (a few percent of the decode window). Measure: STRATA_DECODE_STAGE_TIMERS `gdn` and the commit stage, A/B with loop on and fixed panel prompts; check `strata verify: window up to ... MiB` for the staging growth.
- **Deps and files**: verify.cpp (commit section) plus C3/C4 for the counts. Runs in the verify.cpp batch, after the count helper exists.

#### E2. Side mixer forced off
- **Where**: verify.cpp:3163-3165 `side_mixer_mode = loop_adapter().loaded() ? 0 : g_side_mixer()`.
- **What**: STRATA_SIDE_MIXER (1 or 2: the GDN gates and QSA indexer, or the projections beside) is ignored under the loop.
- **Why**: (b). No comment says why. The default is 0 (verify.cpp:604), so the default run is unchanged; only an explicit STRATA_SIDE_MIXER is overridden.
- **Break if removed**: a pass 2 visit runs the side branch on the side stream while the same layer's pass 1 may still be using the staging. The side branch is written against the layer's own staging (`branch(...)` events per layer), so it needs the per-visit staging of E1 first.
- **Fix**: after E1, the side branch uses visit-indexed staging and events (events are already per visit: verify.cpp:1034). Then drop the `loaded()` term.
- **Cost and measure**: off by default; the switch is only a speed option. Measure with STRATA_SIDE_MIXER=1 and 2, loop on, A/B on repeated prompts.
- **Deps and files**: verify.cpp. Depends on E1 (staging by visit). Low priority: it is opt-in.

#### E3. Fused hit combine off for keep types (types 4, 6, 7)
- **Where**: verify.cpp:4741 `hits_in_combine = !(loop_on && loop_keeps(lp_type)) && ...`; the restore at 4749-4760 (`loop_reuse_save` on pass 1, `loop_reuse_restore` on later passes); the combine chain at 4838-4850.
- **What**: for keep types the GPU hit rows are added into `parts` by a separate call (`moe_hit_add`), then the restore overwrites the reused picks' rows with pass-1 outputs, then the combine runs. The fused combine (`native_moe_combine_multi_hits_added`) would add the hit rows inside the combine, after the restore, so it cannot be used.
- **Why**: (a). The restore must sit between the hit add and the combine: the hit add writes the reused rows (they are overwritten by the restore, so no double count), and the combine reads the restored rows. The fused kernel merges hit add and combine and has no place for the restore.
- **Break if removed**: a reused pick is combined twice (hit add plus restored output) or not at all. Silent wrong output.
- **Fix**: give the fused combine a reuse input (per row and K, a pointer to the pass-1 output or null). The combine reads it in place of the hit row for a reused pick. This keeps one launch per group. The kernel computes the same sum; only its input source changes. (Kernel change: native_moe_combine_multi_hits_added; no change to what is computed.)
- **Cost and measure**: saves one launch per layer per group on keep types (default type is 6, so this is the default decode path). Measure with the stage timer `rows+combine`, A/B with the restore on and off on the same prompts. Quality check: type 6 answers read in full (no score).
- **Deps and files**: verify.cpp and the fused combine in src/kernels/cuda/native_moe.cu (`native_moe_combine_multi_hits_added`). Independent of E1. Must run in the verify.cpp batch, with the kernel change in native_moe.cu.

#### E4. Predicted-skip (look-ahead prefetch skip) off for later-pass targets
- **Where**: verify.cpp:4177-4182 (`pred_mask_ok`, `pred_skip_ok` per dist from `tgt_later`), used at 4227-4228, 4266, 4271.
- **What**: the look-ahead's guess for a target layer on a later pass does not let the stage skip that layer's expert reads (`edge_on`, `tail_on`). Types 1, 3, 4 and the keep types turn it off per dist; type 1 also turns off the mask.
- **Why**: (a) for types 3 and 4 (repair rule): a later-pass pick can be replaced after the guess (the repair decides per pick at the target visit). A skip based on the guess could leave a real pick unread. The right fix is a skip decided at the visit from the device ids, which the later-pass device plan already does (E7).
- **Break if removed**: an expert needed after repair is not read. Silent wrong output.
- **Fix**: after E7 (the device plan decides the skip per step from the ids on the device), the look-ahead's guess can skip the reads for later-pass targets too, because the skip is verified at the visit. Remove `pred_skip_ok` for keep types and type 3, and keep `pred_mask_ok` for type 1 only if type 1 still needs the exact per-pick rule (UNKNOWN until measured; see E7).
- **Cost and measure**: prefetch saves reads on later passes (expert bytes from PCIe/NVMe per token). Guess: decode up to the size of the skipped read share; measure with the stage timer `pcie-wait` and the prefetch counters, A/B on fixed prompts.
- **Deps and files**: verify.cpp. Depends on E7.

#### E5. Learned look-ahead: pass-2 pairs do not learn; labels from pass 0 only
- **Where**: verify.cpp:2366 (`la_loop_set_pairs` called), 3056-3074 (the pair table: a pair learns only when source and target are on pass 0), 4156 (`la_learn_win && (!loop_on || pass == 0)` for the MTP gate), 4356 (`label_pass = la_learn_win && (!loop_on || pass == 0)`); native_router.cu:2466, 2488, 2514, 2605 (`pair_ok` checks), 2776, 2909.
- **What**: the learner's state is per (physical source layer, dist) (`Nsd` pairs, each with a ring of `kLaSlots` live slots). A pair that crosses a pass boundary is not scored, trained or decided (`pair_ok` = 0). Labels (the router's real picks) are taken on pass 0 only.
- **Why**: (b) with a (a) part. The state is keyed by physical layer, so a pass-2 visit of the same layer would share and overwrite the pass-0 ring. Turning pairs off is the simplest guard; the code does not say a pass-2 visit of the same pair is wrong, it says the ring is shared.
- **Break if removed**: pass-2 labels overwrite pass-0 labels in the same ring slots; pairs whose source and target are on different passes would mix samples. Silent drift in the predictor.
- **Fix**: key the pair table and its rings by visit (visits x dists, one ring per visit-pair). The source's saved input and label are then per visit, and a pass-2 pair learns from its own visit's input and label. This needs the learner buffers sized by visits (C8). The pair condition becomes "target visit is the next schedule step at dist", which `la_loop_set_pairs` already computes.
- **Cost and measure**: this turns learning ON for pass-2 pairs (a feature that is off today). Quality risk: the learner's hit rate on pass-2 targets (UNKNOWN until measured: the learner's own held-out check should decide; see project notes on live learning). Measure: the learner's logged hit/miss counters per visit kind (pass 0 vs pass 1+) and the decode tok/s with learning on.
- **Deps and files**: native_router.cu (pair tables, rings: learner code), verify.cpp (pair table, label pass). Two files; needs its own batch: learner first (native_router.cu), then verify.cpp in the verify batch. Depends on C3 (visit counts) only for sizing.

#### E6. Batch windows refused with a loop (`--batch`)
- **Where**: verify.cpp:7590-7592 (`verify: --batch windows do not run with --loop-adapter yet`), and generate.cpp:4410-4411 (the same refusal at the start: `--loop-adapter does not support --batch > 0 yet`). Verify.cpp:9475 is `loop_type_check` (not a batch check: the brief's note on 9475 is about the type check).
- **What**: a batch window walks the layers once (the comment says so: "the batch windows walk the layers once, not the schedule"). The loop cannot run with it.
- **Why**: (b). The batch path was written for one walk over the layers; the schedule walk (`loop_plan`) exists in the single-window path only.
- **Break if removed**: a batch window would walk the layers once and skip pass 2 (or run pass 2 without its state). Silent wrong output. So the refusal must stay until the batch path walks the schedule.
- **Fix**: the batch window iterates the same `loop_plan` as the single window, with visit-indexed staging (E1) and visit-indexed state for each slot (the slot's session must carry the visit state of C1). The per-slot checks at 7592-7598 (`layer_lo`, `gdn_ord0`, `qsa_ord0` equality) must also cover the extra visit carve.
- **Cost and measure**: batch throughput with a loop; measure with --batch 2 and 3 on fixed prompt sets, both loop on and off. Quality: per-slot answers read in full.
- **Deps and files**: verify.cpp (batch path) and generate.cpp (the start refusal, 4410). Large change: runs last in the verify batch.
- **Status (qwen-own-next)**: the refusal is lifted (generate.cpp start check, serve/runconfig.py help). The batch path already walked
  `sched_` (run_slot_rows); what was missing, fixed by reading: (1) capture_commit_batch walked the layers with running counters, so a later
  pass's GDN and QSA visits were never committed; it now walks build_loop_schedule over [lb_, le_) with each visit's gdn_slot / qsa_slot.
  (2) The batch tail snapshot (tail_snap_b_, its stride in the record as `nQall`, and the commit's `nQ`) held one slot per layer, but the
  record indexes it by QSA visit: it is now sized and strided by loop_visit_count(kQsa, 0, n_layers) (= the layer count unloaded).
  (3) init_slots refuses a slot whose qsa_alloc / gdn_alloc differ from the stage's own session (loaded only). Still unverified on a GPU.

#### E7. Later-pass device plan on, pass 0 host plan: an asymmetric rule
- **Where**: verify.cpp:3016-3035 (`loop_dplan_` = loaded && !always_publish && !all_resident; allocates `skip_`, `slot_off_d_`); 3273-3279 (`dpl`: the per-window switch: off with adaptive gate, chain, cyclic split, remote, m_bal, ar, latent, profiler); 4486-4500 (`dplan_s = device_plan_ || (dpl && lp_later)`, and the wait `if (dpl && sidx >= 1) wait_flag_ge(...)`).
- **What**: by default (STRATA_VERIFY_DEVICE_PLAN unset: `device_plan_` = 0) pass 0 plans on the host and waits for the host's plan; later passes plan on the device and skip reads on the device. The same window can have both.
- **Why**: (b). The comment at 3271-3275 says the later pass plans on the device "so the skip is decided per step from the ids on the device", and that the host keeps its waits where the host must see each step. The pass-0 path was not changed to match.
- **Break if removed**: E4's skip (E7's device skip) is lost; the later passes would wait on the host (slower), and the skip decision would move to the host (different results only if the skip were wrong, which it is not with the device check).
- **Fix**: one rule for every visit. Option A: device plan for all visits with `dpl` (pass 0 gets the bounded wait too). Option B: host plan for all visits. The fix chooses by measurement, then removes `lp_later` from `dplan_s`. Option A also removes the `dpl && sidx >= 1` wait being pass-specific.
- **Cost and measure**: the difference is the host wait per step on pass 0 (and on pass 1+ in option B). Measure with `plan-wait` in the stage timers (pass 0 and pass 1+ separately: `stage_ms_` vs `stage_ms2_`), A/B with STRATA_VERIFY_DEVICE_PLAN=1 and unset.
- **Deps and files**: verify.cpp only. Must be fixed before E4. The skip_ allocation (C7) becomes unconditional on loaded, as for the normal path.

#### E8. Pass-1 record for keep types (types 4, 6, 7; default is 6)
- **Where**: verify.cpp:2425-2448 (alloc: `lp_orig_` [core_len][rows][10] int32, `lp_sub_` [core_len][rows] u16, `lp_cnt_` [8], `lp_rec_` fp16 [core_len][rows][10][n_embd] for keep types only, `lp_reuse_` [core_len][rows][10] int32, `lp_enc_` [rows][10]); 3313-3335 (per-step pointers, `lp_pick`); 4345 (`loop_reuse_mark`); 4462-4494 (`loop_reuse_encode`, reuse in the device plan); 4749-4760 (save/restore); 4761-4790 (STRATA_LOOP_SUBERR measurement); 1407-1438 (free).
- **What**: each core layer keeps, for every row of the window, the pass-1 router picks (`lp_orig_`), the substitute bits (`lp_sub_`), and for keep types the real pick outputs (`lp_rec_`, fp16). A later pass reuses a pass-1 real output for a re-picked real expert (`lp_reuse_`).
- **Why**: (a) for the data, and (b) for the allocation. The reuse rule needs each core layer's pass-1 output for every row. No ordinary visit keeps its output after the next layer runs, so this data cannot be an ordinary visit's state. It is per core layer, not per visit, which is the correct shape: pass 1 writes the slice and passes 2.. read it. The allocation is a separate path (C6).
- **Break if removed**: type 6 (the default) reuses nothing and recomputes; type 4/6/7's answers change (reuse is a feature). Removing it outright is a feature loss (owner rule 2).
- **Fix**: keep the data (smallest form: per core layer one slice of the window rows; for keep types the fp16 outputs). Allocate it in the standard window carve and size it with the same function as the other per-visit tables (C6). The `lp_cnt_` counters go in the same struct as the other stage counters.
- **Cost and measure**: VRAM: `lp_rec_` = core_len x rows x 10 x n_embd x 2 bytes = 16 x rows x 10 x 2560 x 2 = 819,200 bytes per row (decode window). Decode tok/s: reuse saves the re-computed experts on pass 2. Measure with the `lp_cnt_` counters (reused entries, later-pass picks) and the `MiB of device buffers` line at verify init.
- **Deps and files**: verify.cpp. Independent of E1-E7 except E10 (the prompt side shares the record's shape).

#### E9. Residual checkpoints R_anchor, R_mprev, R_m0 and the GDN A/B buffers
- **Where**: verify.cpp:2683-2688 (alloc); 3340-3354 (`R_anchor_` save before core_start on pass 0; entry and mixer read `R_anchor_`, `R_mprev_`); 4870-4890 (`loop_after`: save anchor after prelude, `R_m0_` for CD, `R_mprev_` after each core pass); 4948 (`mprev_out` relay in a cyclic split); 3245-3247 (cyclic `mprev_in`); 3624-3628 (`ab_alpha_`, `ab_beta_` for GDN A/B LoRA).
- **What**: `R_anchor_` is the residual after the prelude (layer core_start-1); each later pass's workspace entry reads it. `R_mprev_` is the residual after the previous core visit; the entry and the cross-pass mixer read it. `R_m0_` is the pass-1 core output, used only by LoopCD (cd_omega != 0). `ab_alpha_`/`ab_beta_` are per-token GDN gate buffers used only when a GDN A or B LoRA exists.
- **Why**: `R_anchor` and `R_mprev` are (a): each is read by a later visit after other visits have run, and the normal residual `R_` is overwritten by the next layer. They cannot be ordinary visit state. The smallest form is one copy each per window (T x HC x N floats): the current form. `R_m0` is (a) with cd only. `ab_alpha_`/`ab_beta_` are (c): the buffers are allocated for every loop, but only a GDN A/B LoRA reads them, and own mode has no such LoRA (own mode: no core LoRAs at all; the own-mode description is in include/strata/kernels/loop_adapter.hpp, `loop_adapter_load`).
- **Break if removed**: R_anchor / R_mprev: the entry and mixer read the wrong residual (silent). R_m0: LoopCD changes. ab_*: the GDN A/B LoRA has nowhere to write (loud error or silent wrong gates).
- **Fix**: keep R_anchor and R_mprev (smallest form, documented as the checkpoint pair). Allocate `ab_alpha_`/`ab_beta_` only when some GDN A/B LoRA is loaded (C5). R_m0 only with cd (as now).
- **Cost and measure**: each checkpoint is T x HC x N x 4 bytes (HC=4, N=2560: 40 KiB per row). Measure: the MiB line at init.
- **Deps and files**: verify.cpp (alloc at 2683, uses). Independent of E1-E8.

#### E10. Prompt and decode pass policies differ
- **Where**: verify.cpp:3310-3334 (`lp_pick` setup: `lp_later` and `lp_type` cases), prefill.cpp:4299-4349 (the same cases for the prompt path, `lp_pick.open` etc.).
- **What**: the same rules for stand-ins, budget and exact picks are written twice: once for decode, once for prompt. Each type-specific case appears in both.
- **Why**: (b). The prompt path was written after decode and copied the cases. Not a pass-2 correctness need.
- **Break if removed**: nothing if both are made equal; if one is removed, prompt and decode differ.
- **Fix**: one policy function `loop_visit_policy(type, visit kind) -> LoopPick` in loop_adapter.hpp (or verify.cpp), called by decode and prompt. The current cases move into it unchanged.
- **Cost and measure**: none (code shape). Quality: the same prompt through decode and prompt gives the same picks (equal counts, a test on the counters).
- **Deps and files**: loop_adapter.hpp (header, one definition), verify.cpp, prefill.cpp. Header change: sequential before both.

#### E11. Expert-slot demand counted on pass 0 only (STRATA_LOOP_SLOTS)
- **Where**: verify.cpp:3076-3083 (`loop_slot_counting_on`, `loop_counts_step`); used at 4388 (`pa.want`, `pa.rows`), 5737 (`expert_dispatch_set_counting`), 8565 (same, serve path).
- **What**: the swap round's demand (`want`, `rows`) that decides the expert-slot layout counts pass 0 only, unless STRATA_LOOP_SLOTS=1. The comment says so "the loop does not move slots toward the core layers".
- **Why**: (b), with a policy reason in the comment. Counting pass-2 demand would move slots toward the core (the core's experts are read again on each pass). That is a placement choice, not a correctness need.
- **Break if removed**: slot placement reflects pass 2's demand: a different (not wrong) layout. Owner rule 2 says a feature must not be degraded by the loop; here the layout is degraded by ignoring pass 2.
- **Fix**: count every visit (C9); the placement then follows the visit demand. The STRATA_LOOP_SLOTS=1 switch is removed once a measurement picks the default. UNKNOWN: whether counting pass-2 demand helps or hurts the layout (the comment's concern is a real trade-off, it is not decided by reading).
- **Cost and measure**: decode tok/s and the swap counters (`want`, `rows`) on fixed prompts; A/B STRATA_LOOP_SLOTS=0 and 1 with the stage timers, repeated runs (no single draw).
- **Deps and files**: verify.cpp (`loop_counts_step`, 4388), a measurement first. Not in the first wave.

#### E12. Fused head write off with a loop
- **Where**: verify.cpp:4574-4576 `fuse_head_gr = !loop_on && fuse_head_gr_env && ...`; the switch is opt-in (`STRATA_FUSE_HEAD_GR=1`, verify.cpp:4570-4573), so the default is unchanged; with a loop the write and `loop_after()` (the checkpoints, defined at 4872) run separately (calls near 4897-4905).
- **What**: the final layer's residual write is fused with the head when there is no loop. With a loop the write and `loop_after()` (the checkpoints) run separately (verify.cpp:4897-4903).
- **Why**: (b). The code calls `loop_after()` only in the branch that writes the residual, so the fused head path would skip the checkpoints; nobody moved the checkpoint call.
- **Break if removed**: if the final visit is a core layer on the last pass, the fused path would skip the LoopCD and checkpoint writes. With the checkpoints moved out of the non-fused branch this is not an issue.
- **Fix**: call `loop_after()` before the fused/unfused split, and drop `!loop_on` from `fuse_head_gr`.
- **Cost and measure**: opt-in only; saves one launch per token. Measure with STRATA_FUSE_HEAD_GR=1 A/B, loop on.
- **Deps and files**: verify.cpp. Small. Can go in the verify batch.

#### E13. Fused gr-write off at every visit whose successor reads R
- **Where**: verify.cpp:4897-4910 (the `materialize_after` branch: `gr_write_multi` or `gr_write` then `loop_after()`); the schedule sets `materialize_after` via `next_needs_r` (src/kernels/cuda/loop_adapter.cu:1499): every core step on pass >= 1 has `run_cross_pass_mixer`, so the step before it materializes R.
- **What**: at each pass boundary the residual is written to R (not fused into the next layer's norm), because the workspace entry and the cross-pass mixer read R.
- **Why**: (a) for the mixer (it reads R and m_prev and writes R). The fused write only produces the normalized input of the next layer, not R.
- **Break if removed**: the mixer reads a stale R. Silent.
- **Fix**: the mixer kernel takes the pre-write inputs (`bo`, `inj2`, the old R) and writes R itself, which is the same arithmetic with one fewer launch. This is a kernel-interface change, not a change of what is computed (loop_adapter.cu: `loop_cross_pass_mixer`).
- **Cost and measure**: one residual write per pass boundary per token. Guess: small. Measure with the stage timer `hc-write`, A/B on fixed prompts.
- **Deps and files**: loop_adapter.cu and loop_adapter.hpp (the mixer interface), verify.cpp (the materialize branch). Kernel change: separate batch.

#### E14. Latent experts refused with a loop
- **Where**: verify.cpp:2572 (`verify: this pack's experts are latent: --loop-adapter does not run with latent experts yet`).
- **What**: the latent tail's per-window sequence is per layer, not per visit (the comment).
- **Why**: (b): the latent path was written per layer.
- **Break if removed**: the latent path would run per layer and skip the pass-2 visits. Refusal must stay until the latent per-window sequence walks the schedule.
- **Fix**: the latent code iterates `loop_plan` like the normal path.
- **Cost and measure**: latent-expert packs with a loop. Measure with a latent pack (UNKNOWN which packs exist here; check before measuring).
- **Deps and files**: verify.cpp latent section. Last in the verify batch.

#### E15. Prompt read with a loop: the cyclic layer split off for pass 2
- **Where**: verify.cpp:3273-3279 (`dpl` requires `!cyc`: the device plan is off for a cyclic window); generate.cpp:9946-9989 (`loop_split_cyclic`, `build_loop_itinerary` at the stage setup). Not a refusal: a cyclic split is supported, but the device plan (E7) is off for it.
- **What**: a cyclic split (stage boundary inside the core) runs an itinerary (`build_loop_itinerary`) with its own slot formula (`F(v) + (p-1)*h + r`), which is a second copy of the visit slot formula.
- **Why**: (a) for the itinerary ordering (the slots must match session_init's carve), (b) for the separate formula.
- **Break if removed**: a cyclic split's pass-2 state lands in the wrong slot. Silent.
- **Fix**: one visit-slot function used by `build_loop_schedule`, `build_loop_itinerary` and `session_init` (C1-C3). The device plan for cyclic visits follows E7.
- **Cost and measure**: cyclic split decode with and without E7 device plan. Measure with two GPUs (UNKNOWN whether the box has two; check before measuring).
- **Deps and files**: loop_adapter.cu (itinerary), session.cpp (carve). Depends on C1-C3.

### Prefill (src/prefill/prefill.cpp, and generate.cpp for the start checks)

#### E16. Layer-major prompt read refused for keep types and cd; segmented read
- **Where**: prefill.cpp:5986-5993 (refusal: `lm && loaded && (loop_keeps(prefill_loop_type) || cd_omega != 0)`); generate.cpp:4413-4416 (the same check at start, plus the KV-prefetch check at 4420-4425); prefill.cpp:6636-6650 (segmented read: `n > 2*T`, halved while the admission refuses; the comment says "a looped prompt's layer-major state is three residuals per token"); prefill.cpp:6049-6051 (host admission: `need += n_dev * D * 4 * 2`).
- **What**: the layer-major read (every chunk of a layer before the next layer) cannot hold the pass-1 record (819 KB per token for type 4/6/7) or the cd state, so it refuses. Long prompts are read in segments (each segment a full layer-major pass) because the pinned host copies of R, R_anchor and R_mprev do not fit at once.
- **Why**: (a) for the record: in layer-major order a layer's pass-1 record must be kept until its pass-2 visit, which happens after every other layer's pass-1 visit, so the record is needed for all tokens of the prompt (for a 48k-token prompt, 819 KB x 48k = about 39 GB: infeasible, which is why the default maps 6->2). (a) for the checkpoints: R_anchor and R_mprev per token are carried across visits in layer-major order. (b) for the refusal itself: the loop types were not written for layer-major.
- **Break if removed**: refusing is the only safe answer with the record; removing the refusal without the fix gives wrong pass-2 picks.
- **Fix**: for keep types in layer-major order, the record must be per token for all core layers. Smallest form: store the record in host RAM (fp16 per token per core layer, 819 KB per token) when the prompt is short enough and read the prompt in segments otherwise (the segmentation already exists). The refusal then becomes the segment sizing rule, not a refusal. UNKNOWN: whether the RAM admission allows type 6 on a 48k prompt; check the host floor on the target machine first.
- **Cost and measure**: prompt tok/s for type 6 vs type 2 (the default mapping). The 6 Dec measurement: 80 -> 198 tok/s with type 2 (the comment at verify.cpp:9431-9437, 48k prompt, RTX 3060). Any type-6 layer-major number must come with its RAM budget.
- **Deps and files**: prefill.cpp, generate.cpp (the start check at 4413-4421). Depends on E17 (the prompt type).

#### E17. Prompt type mapped to the decode twin that keeps nothing (6->2, 7->5)
- **Where**: verify.cpp:9427-9438 (`prefill_loop_type`: `t == 6 ? 2 : (t == 7 ? 5 : t)` at 9437); used in prefill.cpp (lrec, lp_pick, layer-major gate).
- **What**: the default prompt does not keep the pass-1 record. Decode keeps it.
- **Why**: (a) for capacity (E16) and (b) for speed (the chunk grows 1536 -> 4096 tokens when the record leaves the loan).
- **Break if removed** (the mapping, not the feature): the prompt would keep the record (E16), slower and with RAM limits. So the mapping is not a bug; it is a choice of algorithm for the prompt (type 2 = recompute).
- **Fix**: no removal until E16 can carry the record. Then the same type for both (type 6), or a per-visit policy (E10). Until then this stays and is listed as a documented difference: the prompt's pass-2 picks are recomputed, not reused.
- **Cost and measure**: prompt tok/s and the answers on a panel (equal answers under both, per the 6 Dec test). UNKNOWN: whether reuse changes the prompt's answers at all; the 6 Dec note says "the same answers" on one prompt set only.
- **Deps and files**: verify.cpp (`prefill_loop_type`), prefill.cpp. Depends on E16.

#### E18. Pass-1 record loan in the prompt loan (LoopRec)
- **Where**: prefill.cpp:1017-1030 (`struct LoopRec`, `rec_borrowed`, `rec_cap`); 1833-1834 (the record taken from the loan); 2607-2608 (the same in the loan's count); 3500-3502 (`m.lrec.ensure`).
- **What**: the prompt's pass-1 record (per chunk, per core layer) is a slice of the chunk's loan, sized for the largest chunk so far.
- **Why**: (a) for the data (the chunk-major pass 2 of a layer needs its chunk's pass-1 record, so it is per chunk, which is correct) and (b) for the loan: a separate carve. The chunk-major read is fine; the loan carve is the (b) part.
- **Break if removed**: the record would need a separate allocation (more VRAM per chunk) or chunks shrink (slower). Not a correctness problem.
- **Fix**: keep the per-chunk record; count it in the same take list as the other per-chunk buffers (C13). No separate loan path.
- **Cost and measure**: chunk size (the chunk-scan logs) and prompt tok/s. A/B with STRATA_PREFILL_LOOP_TYPE=6 vs 2 on fixed prompts (repeat, not one draw).
- **Deps and files**: prefill.cpp only.

#### E19. K/V prefetch refused with a loop
- **Where**: prefill.cpp:3001-3004 (`kv_prefetch && loaded()` refused); generate.cpp:4420-4425 (the same at start).
- **What**: the K/V prefetch stages the next layer's K/V prefix once per layer. With a loop the next visit is not the next layer.
- **Why**: (b). The prefetch takes "next layer = layer + 1"; the schedule has `loop_plan[sidx+1].layer` as the next visit.
- **Break if removed**: the prefetch would stage the wrong layer's K/V (silent wrong attention) if the next layer were taken as layer + 1.
- **Fix**: the prefetch takes the next visit from the schedule (`loop_plan[sidx + 1]`), with its K/V state index from the visit's QSA slot (C3). Both refusals go.
- **Cost and measure**: prompt tok/s with STRATA_KV_PREFETCH=1 vs 0 on a loop run. Note the prefetch is opt-in (default off).
- **Deps and files**: prefill.cpp (K/V prefetch path), generate.cpp (4420-4425 check). Depends on C3 (QSA visit slots).

#### E20. Prompt residual checkpoints on the host (layer-major): anchor, mprev
- **Where**: prefill.cpp:3150-3151 (`anchor`, `mprev` per chunk, host); 3813-3834 (device checkpoints and the entry/mixer for layer-major); 5774-5820 (copy of R, R_anchor, R_mprev to host per visit: `lmh.anchor`, `lmh.mprev`); 6119-6121 (host arrays, n x D floats each).
- **What**: in layer-major order the residual checkpoints of each visit go to pinned host memory, because the next visit reads them after the whole layer-major pass moved on.
- **Why**: (a): the same reason as E9 (a later visit reads a checkpoint after other visits ran), with the whole prompt in flight.
- **Break if removed**: the entry and mixer read the wrong residual (silent).
- **Fix**: keep (smallest form). Size the host arrays from the visits of the checkpoint kinds (C14), not from the loop flag.
- **Cost and measure**: host RAM: 2 x n x D x 4 bytes (D = HC x N = 4 x 2560 = 10240: 80 KiB per token for both). Measure: the layer-major admission line (prefill.cpp:6049-6058) and RAM floor.
- **Deps and files**: prefill.cpp. Part of E16.

#### E21. Prompt pass policy written twice (see E10)
- Same as E10 for the prompt path (prefill.cpp:4299-4349).

### Kernels (src/kernels/cuda/loop_adapter.cu)

#### E22. Kernel scheduling: no exception found
- The loop kernels launch on the visit's stream (`cs`) with `pass_idx`, one launch per (pass, layer). Host syncs appear only in setup (loop_adapter.cu:281-296 allocation and copy, 1386 own parameter set). No per-pass allocation in the step path.
- **Note**: the cross-pass mixer (line 1684-1748) launches a copy when `core_step` is 0 (1703) and the kernel path otherwise. That branch is data-independent and does not depend on the pass beyond `pass_idx`. No exception; kept as is.

### Session and conversation state (src/core/session.cpp, src/core/conversation_state.cpp)

#### E23. Extra slot terms in the session carve
- Covered by C1, C2, C3 above. Visit-count helper is the fix. Not a separate exception.

## Measurement counters and logs already in the code

- `strata verify: window up to N tokens, X MiB of device buffers` (verify.cpp:3037): the device buffer total at init. Use it for every VRAM claim above.
- `strata loop: STRATA_LOOP_TYPE=N in force (...)` (verify.cpp:9483): the type in force, printed once.
- Stage timers (`Verifier::stage_report`, verify.cpp:1143 print; `stage_ms_` for pass 0 and `stage_ms2_` for pass 1+, verify.cpp:860-861). Use for E1, E3, E4, E7, E13 splits.
- Loop counters `lp_cnt_` (8 slots: substitutes, later-pass picks of them, later-pass picks, reused entries; plan calls and device-planned calls, reused-not-resident) and their print.
- Prompt: `m.lrec.report()` (prefill.cpp:1086-1095) prints the prompt's pass-1 counters.
- Measurement-only (must not be counted as features): STRATA_LOOP_SKIP, STRATA_LOOP_SUBERR (`lp_sube_`, `lp_shout_`, `lp_shplan_`). They allocate only when the env is set; they are not exceptions.

## Measurement rules (from project memory, applied to every A/B above)

- The 8095 server is the user's (project memory: hands off, 5 Dec). Measure on a non-serving box or after the user's go. Do not touch the GPU or 8095 while the user tests.
- Repeat every A/B; a single draw is not a result. Use distinct prompts per arm (the prompt cache persists across restarts).
- Set STRATA_LEARN_PROFILE=0 in A/B legs (the engine saves a learned profile at start).
- Quality is read, not scored: read the full answers on a fixed panel and say what changed.
- Degeneration (artefacts, loops, stray tokens) and degradation (wrong answers) are reported separately.

## UNKNOWN (decide by the experiment named)

- U1. Whether counting pass-2 expert demand (E11) helps or hurts placement. Experiment: A/B STRATA_LOOP_SLOTS 0 vs 1 on repeated fixed prompts, swap counters and stage timers.
- U2. Whether learning on pass-2 pairs (E5) helps the predictor. Experiment: learner's own held-out check per visit kind, with pair learning on and off.
- U3. Whether type 6 fits the 48k-prompt layer-major host RAM (E16). Experiment: the layer-major admission line on the target box with STRATA_PREFILL_LOOP_TYPE=6 and a 48k prompt, after the segmentation rule is in place.
- U4. Whether a device plan for pass 0 (E7 option A) is faster than the host plan. Experiment: stage timers `plan-wait` with STRATA_VERIFY_DEVICE_PLAN=1 vs unset, loop on.
- U5. Qwen3.8 layer counts (core GDN and QSA counts, qsa_interval) and so the exact extra VRAM of T passes. Experiment: read the loaded geometry, then the `MiB of device buffers` line with --loop-passes 1 vs 2 at the same context.
- U6. Whether the batch window (E6) and the latent path (E14) run on the box and model available here. Experiment: check the packs and the GPU count first.
- U7. Whether the fused combine with a reuse input (E3) gives the same bits as the restore path. Experiment: byte compare of the combine output on a fixed window (not a quality score).

## Dependencies and batches

Files (for disjoint edits):
- verify.cpp: E1-E4, E7, E8 (checks), E9, E10, E11, E12, E14, E6, C4-C7, C9.
- prefill.cpp: E10 (prompt side), E16, E17 (prompt side), E18, E19, E20, C10-C14.
- generate.cpp: E6 (start refusal 4410), E16 (start check 4413-4421), E19 (start check 4420-4425), pipeline refusal (5038, see E21b below).
- session.cpp, conversation_state.cpp: C1, C2.
- loop_adapter.hpp (header: visit-count helper, policy function), loop_adapter.cu (C3, the mixer kernel interface E13): header change is shared by everything, so it goes first.
- native_router.cu: E5 (pair tables), C8.
- serve/engine_switches.py: About-page rows for any new or removed switch (STRATA_LOOP_SLOTS, STRATA_VERIFY_DEVICE_PLAN if changed, STRATA_FUSE_HEAD_GR, STRATA_SIDE_MIXER for the loop).

Pipeline windows (generate.cpp:5036-5039): `--pipeline-windows` is turned off with a loop ("its passes revisit the core's layers in turn"). This is a feature refusal, labelled E21b here:
- E21b. Where: generate.cpp:5038. Why: (b); the cyclic layer split (build_loop_itinerary) already runs visits across stages, so the pipeline's per-stage hand-off can follow the itinerary. Fix: the pipeline takes its hand-offs from the itinerary (the same as the cyclic split). Cost: decode tok/s with pipelined windows on a layer split. UNKNOWN whether the pipeline's hand-off timing works with a cyclic visit order: experiment on two GPUs. Deps: generate.cpp, after C1-C3 and E15.

### Proposed order (smallest risk and biggest gain first)

Wave 0 (no file conflicts, can run in parallel):
1. **Batch A (loop_adapter.hpp, loop_adapter.cu, session.cpp, conversation_state.cpp)**: C1, C2, C3: one visit-count helper from the schedule, used by session carve, conversation sizes and the loop functions. Memory is unchanged (same formula, one source). Header first, so the rest can build on it. Gate: session carve tests and the `MiB` line identical with loop on.
2. **Batch B (native_router.cu)**: E5 pair tables and rings keyed by visit (C8). Learner-only file. Needs U2 for the decision to turn on; the code change can be built with the switch default off until the held-out check decides. Note: the owner rule says the feature must be ON with a loop, so the default must be decided by that check, not by this survey.

Wave 1 (after Wave 0 header is in):
3. **Batch C (prefill.cpp)**: C10-C14 (residual checkpoints and records counted by the take list), E18, E19 (K/V prefetch on the schedule), E20 host sizing. Gate: prompt tok/s and the layer-major admission line unchanged for type 2; K/V prefetch A/B.
4. **Batch D (kernel: loop_adapter.cu mixer interface, E13)**: small; after Batch A (same file). Can run in parallel with Batch C.

Wave 2 (verify.cpp alone, sequential inside the batch, in this order):
5. E12 (head fusion, opt-in, small).
6. E2 (side mixer, opt-in; needs E1 for per-visit staging, so do E1 first: order is E1, then E2).
7. E1 (batched commit by visit; C4).
8. E8 + C6 (pass-1 record in the standard carve).
9. E9 + C5 (ab buffers only when used; checkpoints kept).
10. E7 (one device-plan rule; measure U4 first).
11. E4 (predicted-skip for later targets; needs E7).
12. E3 (fused combine with reuse input; kernel side in the native combine file, also verify.cpp batch).
13. E10 policy table (header change: must come before Wave 2 items that use it; move to Wave 0 if used).
14. E14 latent (last in the verify batch).
15. E6 batch windows (last; largest change; needs C1-C4 and E1).
16. E11 slot counting (measurement first, U1).

Wave 3 (after prefill and verify batches):
17. E16 + E17 (layer-major type 6 with host record; prompt type decision). Needs U3 and both prefill.cpp and verify.cpp.
18. E21b pipeline windows (generate.cpp). Needs E15 and C1-C3. Needs two GPUs (U6).
19. generate.cpp start checks (4410-4425, 5038): removed as each feature lands (each removal in the same change as the feature it guards, not before).

Every flag added or removed gets its About-page row in serve/engine_switches.py in the same change.

## Not decided by reading (UNKNOWN list above)

U1-U7 are the open items. No code change in this survey depends on a guess; each one has the experiment named above.

## E22. A window that runs fewer or more passes than the loaded count (the per-window pass choice)

- **Where**: verify.cpp `seg_eligible`, `capture_seg`, `seg_decide`, `seg_fill`, `seg_at` (in record_window), the chain launch in `run`; `seg_plan_window`, `seg_probe_shadow`, `seg_restore_tails`, `set_pass_confidence`, `route_budget_window` (`win_pass_all`); verify_kernels.cu is untouched (`logits_margin_rows` is reused); generate.cpp (--loop-auto, the measured cap, the confidence hand-off before `ver.run`); docs/OWN_MODE_LEARNER.md 9.12.
- **What**: STRATA_LOOP_SKIP=on (stop after one pass when the window is confident) and STRATA_LOOP_MORE=on (a pass beyond the second only while the window is not confident after the pass before it) make a window run k of the N loaded passes. Confident = every draft row's drafter probability is at or above the re-check gate's P_HI (0.9 at the start, STRATA_RECHECK_P_HI, static with the gate off, live with it on): the USER's threshold decides, nothing is learned. Shadow windows guard it: each first runs the TRUE stop path (run() again as a genuine stop after pass j: pass graphs, fill, coda, head), keeps the tokens that window emitted, rewinds the indexer tails, and runs every pass; a cut is withdrawn only when the held-out confident windows prove the stop's emitted tokens differ from the full window's more often than STRATA_LOOP_SKIP_RISK allows (mean miss - 1.28 se > risk), and armed again on recovery. First measurement (the first, wrong build): a coda-less logit lens (final mixer + head on the residual at the core's exit) compared with the final token gave agreement 0 of 16-60 shadow samples in every leg; that compares what no stop does, because a real stop still runs the coda (a third of the model). The lens is removed. Pass 2 is still more visits of the same pipeline: the chain is the same record_window cut at the core exit of each pass, and the passes not run get a state fill from the last pass that ran (K/V append and indexer append with the same kernels, GDN staging rows copied, a one-token self-committing window advancing the slot with its own two kernels).
- **Carve-outs it keeps**: none new in sizes (the slots are the existing per-visit rows; one extra buffer, `seg_kv_`, one K and V row set per core QSA layer, only when a button is on). The chain is refused, with one log line, wherever a path cannot cut at a pass boundary (see 9.12 "Refusals"); those windows run every pass.
- **Re-check**: control windows, exact successors, audit windows and windows with gate-held rows always run every pass and are no samples (`win_pass_all`); with STRATA_FRAGILE_RECHECK off nothing changes.
- **Cost**: a shadow window runs one extra stopped window per owned cut (wall ms measured, printed with the saving a stop makes and the cadence; it stretches the cadence so the probes cost at most the risk share of the best saving) and an ordinary window nothing. Until every owned cut is validated (held-out ROW 0 agreement, 12 Dec) every confident window is a shadow, so the probe cost is paid at the confidence rate until then. The probe's state side effects (the indexer state rewound: tails, dead key, pooled rows, block position; K/V cells, staging rows rewritten by the full window that follows; the own learner's sums absorbed) are argued in 9.12.
- **Not covered**: per-token skipping (9.13), batch windows, windows with no drafter confidence (they run every pass). None is silently degraded: a refusal is logged and the single graph runs every pass.
- **Output changes found by reading (12 Dec, not yet confirmed by a run)**: (1) a stop was taken on the drafter confidence alone (the user's threshold, no validation): fixed, a cut now stops only once validated on row 0 with the derived held-out minimum (22 at risk 0.1). (2) The own step max moved (0.1 to about 0.4) when the pass-choice measure ran; now the move is fed only by clean windows (full, not a probe, not a shadow) and sits on one STEP MOVE line, to be decided after the S0/S4 legs (the leg STRATA_LOOP_OWN_STEP_MAX=0.1 pinned tests whether it was the first-token change). (3) The pass-choice path changes what a shadow window's full run sees only through the expert residency the probes touch (statistics: the cache and the stand-in residency read by the route are state the probe's picks change); not changed here, a candidate to confirm.
- **Unverified**: never compiled or run. The first GPU test is 9.12's plan.

## E23. The pass choice on the prompt read (skip only; more is off there)

- **Where**: prefill.cpp `PfLearn`, `PfRun`, `pf_cut`, `pf_fill_chunk`, `pf_fill_gdn`, the layer-major driver loop and the run_chunk step loop; kernels.cu `rows_rel_change`; docs/OWN_MODE_LEARNER.md 9.14.
- **What**: STRATA_LOOP_SKIP=measure|on applies to prompt segments (layer-major) or chunks (chunk-major): one host decision at the pass boundary, from a robust summary of the rows' entry changes, with prefill's own learner (separate samples, 16 units, held-out check, shadow units). STRATA_LOOP_MORE does nothing on the prompt (one log line per read).
- **Carve-outs it adds**: pinned host K/V rows (4.6 KB per token and core QSA layer) only while a stop is possible, counted in the layer-major admission and dropped (read runs every pass) when they do not fit; no loan or per-token change otherwise.
- **Approximation**: a stopped unit's later-pass GDN state is a copy of the last run pass's (printed once); K/V and indexer rows are exact appends of the last run pass's rows.
- **Not covered**: more passes on the prompt, per-token skip, layer split / pipeline / cyclic / peer reads (refused with one line). Never compiled or run.
