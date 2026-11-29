# Q2 / Q3 on the DeepSeek engine: per-layer thresholds, budget and learning (branch ds-q23)

Ported from the Qwen engine ("main"): `src/core/expert_source.cpp` (the live per-layer thresholds, `STRATA_LAYER_LEARN`, `STRATA_LAYER_SUB`).
Everything is live: learned from the engine's own work, no table, no capture, no outside file. Not built or run when written (the lead builds and tests).

Files: `src/dsv41/ds4_layer_rule.hpp` (pure host logic, `strata::ds4::lr`), `src/dsv41/ds4_model.cu` (`layer_rule_init`, the serve lane, the `route_publish` call, `save_profile`, `lr_selftest`), `src/dsv41/ds4_kernels.cu(h)` (`route_publish` takes `budget_mult`).

## What was global in DeepSeek, and what is per layer now

| global today | per layer now | switch |
|---|---|---|
| `DS4_DISK_SKIP_W`: a pick is left out when its share of its token's route weights is below one number (opt-in, changes answers) | one threshold per layer, `tau_l = c * shape_l`; the scale `c` is solved so the layers together leave out as many picks as the flat rule | `DS4_LAYER_LIVE` (default on, acts only when `DS4_DISK_SKIP_W > 0`) |
| the stand-ins' budget (`STRATA_ROUTE_BUDGET`, tuned live by the budget tuner) | a per-layer multiplier of it (the tuner still tunes the shared base) | `DS4_LAYER_SUB=1` (opt-in) |
| nothing measured the cost of a drop | per layer, from the CPU lane's own outputs | `DS4_LAYER_LEARN=1` (opt-in) |

Other switches: `DS4_LAYER_SHARE=<0..1>` (default 0: the flat rule's own skip count; >0: skip that share of the candidate picks), `DS4_LAYER_LOG_LAYERS=1` (the report lists every layer), `DS4_LAYER_SELFTEST=1|2` (GPU-free test; 2 also ends the process).
Nothing turns the weight rule itself on: `DS4_DISK_SKIP_W` stays the experimental opt-in it was. With it unset and neither LEARN nor SUB set, the module is not created and the code path is the old one (`dsk_tau == disk_skip_w`).

## Per commit

| main commit | what | here | main's default |
|---|---|---|---|
| 7fb4a7fc5 `STRATA_LAYER_SENS=<file>` | threshold scaled per layer by a sensitivity file (tools/layer_sens_qwen.txt, from an offline block-output error map) | NOT PORTED: it is an offline calibration file. Its live form is the shape taken from the router weights (7bfa736b3 below) and the measured cost (6cd16415c) | opt-in (file) |
| 80b2a3dfc `tools/layer_table.py`, `layer-sens.txt` reload | the table is made offline from a router trace and the GGUF | NOT APPLICABLE (offline table, a Python tool) | table optional, no file = flat |
| ee14a3a91 live capture, `STRATA_LAYER_LIVE` calibrated by the table | capture segments for the table tool; the router "confidence" statistic calibrated by the table | NOT PORTED: capture feeds the offline table; the statistic was removed by main itself in 7bfa736b3 ("ran the wrong way") | capture opt-in |
| 7bfa736b3 equal-skip allocation, earn mode | shape from the running histogram, scale solved for the flat rule's skip count; "earn" = start at 0 until a table exists | PORTED (`lr::shapes`, `lr::solve`, `LayerRule::refresh_locked`). Earn mode NOT PORTED (it waits for the offline table) | system-driven allocation ON (with the default weight rule, share 0.5); earn opt-in |
| c39063d2b smoothed, settles | 0.7 old + 0.3 new; fed 1 window in 16 and re-solved every 1024 once no layer moved over 3% in 6 re-solves; a move over 10% wakes it | PORTED unchanged (`kSmoothOld`, `kCalmNeeded`, `kSettledFeedEvery`, `kSettledEvery`, `kWakeMove`) | on |
| 20e4f763d stop asking | the per-layer stand-in budget is pushed only when a generation counter moved; nothing rewritten while within 3% | PORTED in the form that fits here: `LayerRule::generation()` moves only when the thresholds or multipliers really change; the multiplier is a host argument of the launch (no CUDA graphs here), so nothing is pushed to the device | on |
| 6cd16415c per-layer learning | FULL mode: an unsettled layer runs exact and measures `w^2 |y_e|^2` of every missed pick; settles at SE <= 10%, 64..4096 picks; `STRATA_LAYER_SUB` budget from `1/sqrt(cost)`; SAMPLE mode; low-rank copies | PORTED: the FULL mode, `DS4_LAYER_SUB`. NOT PORTED: SAMPLE mode (needs an extra exact pool call; FULL gets the measurement for free here) and `STRATA_LOWRANK` (needs `lowrank.bin` from an offline fit; opt-in and unproven on main) | `STRATA_LAYER_LEARN` opt-in (=1 is full), `STRATA_LAYER_SUB` opt-in, lowrank opt-in |

Our defaults: the allocation is on whenever the weight rule is on (as main), learning and the budget stay opt-in (as main). Where DeepSeek differs from main: main's weight rule is on by default, DeepSeek's is opt-in because it changes answers.

## How each value is computed from real work

- Histogram: in the serve lane, for every pick the CPU lane would compute (not computed on the device) at rank >= the stand-ins' floor, its share of its token's route weights, `x = w / sum of the token's weights`, goes into a log-binned per-layer histogram (48 bins, 1e-4..1). Layers below `DS4_DISK_SKIP_FROM` are left out of the allocation.
- Shape: `shape_l = clamp(mean over layers of m10 / m10_l, 0.25, 4)`, `m10_l` = mean share of the layer's weakest 10% of picks. A layer with fewer than 100 picks has no shape and keeps the flat threshold.
- Scale: `c` by bisection so `sum_l below(l, c*shape_l)` equals what the flat threshold skips (or `DS4_LAYER_SHARE` of all picks), uncovered layers counted at the flat threshold. Fewer than 2000 picks seen, or a target under 20 picks: every layer keeps the flat threshold. `tau_l <= 0.5`.
- Cost (LEARN): while a layer is unsettled the weight rule skips nothing there and, after the CPU lane computed its picks, each pick at rank >= floor gives `w^2 * |y|^2` from `c_yd` (the per-slot down output, already in host memory; the sum over D floats). Welford mean per layer.
- Held-out check (new, not in main): samples alternate between a fit half and a hold-out half. A layer settles only when n >= 64, both halves >= 32, SE <= 10% of the mean (or n = 4096) AND the two halves' means agree within 25%. At the cap without agreement the layer starts over (counted as a restart) and keeps today's value meanwhile. The report prints the mean and max disagreement of the settled layers.
- Budget multiplier (SUB): settled layers `(1/sqrt(cost_l)) / mean over settled layers`, clamped 0.25..2; an unsettled layer takes the live weight shape (mean 1, 0.25..4) when there is one, else 1. It multiplies the budget in `route_publish_kernel` (`w x gap <= budget * mult`) for decode tokens of trunk layers. The prompt stand-in kernel and the mask's budget test keep the shared budget.
- A settled layer wakes (learns again) when its threshold moved more than 10% from the one it settled at.

## What can change results, and the safeguards

- A layer with too little data uses the flat value: threshold `DS4_DISK_SKIP_W`, budget multiplier 1. The per-layer multiplier never touches picks below the stand-ins' floor (`i >= dsk_rank` as before).
- Whole or nothing: state is one file `<pack>/layer-rule.bin` (histograms, cost statistics, settled flags). Written to `.tmp`, checked (fwrite, fflush, fclose), then `std::filesystem::rename`; a failure removes only the `.tmp`. Read: exact size, magic, version, model fingerprint (FNV of layers, experts, picks, dim, route scale, expert blob bytes), layer count, bins, finite values. A file that fails is moved to `layer-rule.bin.rejected` (kept, not deleted) and the run starts fresh. A restart never deletes state. Saved after each request (with the profile), every 1024 windows, nothing when unchanged.
- `settled` flags are applied from a file only to a run with `DS4_LAYER_LEARN=1`.
- Cost of learning: layers run exact until they settle, so a run with `DS4_LAYER_LEARN=1` and the weight rule on skips nothing in unsettled layers (slower first, like main's full mode). Layers whose tail picks are rarely computed by the CPU lane settle slowly and keep the flat value until then.

## Log lines (stderr)

- Start: `ds4: layer rule: on - per-layer weight thresholds ON|off (flat ...), cost learning ..., per-layer stand-in budget ...; N layers (...); state: new|loaded|fresh ...`. No line at all means the module is off.
- Every 1024 decode windows: `ds4: layer rule: window W: weight samples per layer min/median/max ...; thresholds: K layers have their own value, a..b (xA..xB of the flat t); picks left out: S by the per-layer rule, F by the flat rule, D decided differently (P% of the flat count; this interval ...); cost learning: K of N layers settled, cost samples per layer min/median/max ..., held-out gap mean/max, R restarts; stand-in budget multipliers a..b (K layers off 1)`. `DS4_LAYER_LOG_LAYERS=1` adds one line a layer.
- Events: `thresholds settled ...` / `moving again`, `layer N settled after n picks: weighted drop cost ... held-out half differs by ...%`, `layer N started over ...`, `layer N woke ...`, `... does not match this model ...: kept as ....rejected`.

What a test should look for: "does it act" = `D decided differently` > 0 and `K layers have their own value` > 0 with `x` ratios away from 1 (weight rule on); `cost samples` growing and `layers settled` rising (LEARN); multipliers away from 1 (SUB). With `DS4_LAYER_LIVE=0` and no LEARN/SUB, D must stay 0 / no module. Run `DS4_LAYER_SELFTEST=1` first: it prints one line a check and `ds4 LAYER-SELFTEST: PASS`.

## Self-test (`DS4_LAYER_SELFTEST=1`, GPU-free, runs at start before the stand-in setup; `=2` exits after)

Synthetic 12 layers (two with too few picks): solve ok and covered count; too-few layers keep the flat value; equal skip count; tighter threshold on the layer whose weakest picks weigh more; the cost-weighted error of the skipped picks per-layer <= flat (the true cost is made to grow with the weights, so this checks the mechanism, not the real model); share mode; stable layers settle, a layer whose halves disagree does not and restarts at the cap, a 10-sample layer does not settle; the budget multipliers (costlier layer tighter, mean 1, unsettled 1); the state file round-trips, a different fingerprint and a truncated file are rejected and kept aside.

## Risks

- Not compiled or run here. The first build may need small fixes; the self-test is the first thing to run.
- The cost `w^2 |y|^2` is absolute (grows with depth, as on main) and is the cost of DROPPING a pick, used as the proxy for the cost of a stand-in in the budget multiplier (as main does).
- The histogram population is every CPU-lane pick at rank >= floor, whether or not its pages are in RAM; the actual skip also needs `!in_ram`, so the real skip count in a layer follows its RAM share and can differ from the target.
- With the weight rule off, LEARN has no behaviour effect (nothing is skipped) and SUB uses only the weight shape or measured cost.
- Samples per layer accumulate at the CPU lane's rate of tail picks; a layer may need many tokens, kept across restarts in `layer-rule.bin`.
- The stand-in budget tuner and the flip re-check measure risk as `w x gap` as before; a per-layer multiplier changes which picks take a stand-in, so a tuner run at a different multiplier set learns a slightly different base budget.
