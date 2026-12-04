# `--batch` stage 2 on the DeepSeek engine: two slots in turn

Status: **compiled; GPU-free unit test passes; the engine has not been run.** Opt-in: `--batch 2` (with `--serve`).
Two slots take whole decode windows (one token) in turn; no shared pass, no speed claim. Without `--batch` nothing is
allocated and no path differs (`o.batch == 0` guards). What the Qwen engine does and what is still missing:
`BATCH-ds-qwen-map.md`.

## How the state is separated

Every kernel reaches a conversation through `Layer::win`, `c_kv`, `c_score` and `Src::ckv`, `ik`. With `--batch 2`
each has a second buffer (`*_other`), allocated beside the first, and `Impl::select_slot` swaps the pointers (and the
host state) with the device streams idle. A start whose second set does not fit fails and names `--batch-context`.

## Inventory of cross-token state

Lines are of `src/dsv41/ds4_model.cu` unless said; "struct" means the named struct, searched by name.

| State | Where | What was done |
|---|---|---|
| window ring `Layer::win` | struct `Layer` (~1044) | second buffer, swapped |
| compressor partial group `c_kv`, `c_score` | struct `Layer` | second buffer, swapped |
| compressed K/V rows and index keys `Src::ckv`, `ik` (card, or RAM under `STRATA_KV_HOST`) | struct `Src` (~1100) | second buffers, swapped |
| position, tokens, Engram ids, checkpoints, `slot_held`, rollback ring | `Slot` (`Impl::conv`, ~1390) | second `Slot`, swapped |
| `cur_topk_n`, `cur_cand_n` (carried from window to window by `plan_window`) | ~1424 | second arrays, swapped |
| logits (`d.logits`, `n_logits`, `logits_all`, `chunk_logits`) | ~17050 | not carried: each step is sampled before the next switch; marked empty on a switch |
| `d.topk`, `d.cand`, `d.ext`, `d.scores`, `Chunk` buffers, `h_*` staging | per window | scratch, shared. Assumed written before read in each window (a one-at-a-time run after `reset()` relies on the same) |
| `snap_win`, `snap_kv`, `snap_sc` | within one `feed_mark` | scratch, shared |
| `ring_bak`, `c_snap`, `c_rows`, DSpark rings, `h_taps` | speculative windows | drafter not loaded in batch |
| `imgs` | `set_images` | pictures refused (`GENI`, `BGENI`) |
| `progress`, `cancel`, `halted`, `pf_end` | per prompt pass | reads are one at a time |
| sampler: seed, counter | `ds4_main.cpp` serve | per slot; with a seed the counter starts at 0, else a block of the process counter |
| penalty window | serve | request refused |
| router non-finite flag | engine-wide | read after every slot step and after a request |
| kept conversations (`STRATA_DS4_SLOT_KEEP`, set by the server by default) | serve | off, said at start; each slot keeps its own last conversation |
| look-ahead learner (default on) | `la_init` | off, said |
| prompt chunk learner (default on) | `chunk_learn_pass` | off; its key includes `/batch2` |
| VRAM / RAM reserve learning | `vram_reserve_key` | keyed `/batch2` |
| expert profile | `own_profile` (`ds4_batch.hpp`) | `<profile>.batch2` |
| tuner, `tune_*`, `fr_*`, `ml_*`, learn / subfit / balance tables, `req_*` strictness | stand-ins | stand-ins refused, so none runs |
| expert placement, swaps, heat, RAM store, CPU lane, Engram row cache, path model (measured at load) | engine | shared on purpose (the same weights whoever asks) |

Stage 1's "not moved" list is covered by the rows above (`tune_*`, `req_*`, `ml_*`, `fr_*`, `pf_*`, `imgs`, callbacks,
taps, `Layer`/`Src` buffers, `serve()` locals).

## Refused

**Superseded by the feature pass (`BATCH-ds-handover.md`, "Feature pass" and "Still refused or not started").** The list
below is the stage-2 state, kept for history; the current policy is in `ds4_batch.hpp` (`refused_env`) and the handover.

* At start (exit 2): `--batch` above 2; `--batch-context` without `--batch 2`; without `--serve`; more than one GPU;
  any of the switches in `refused_env` (`ds4_batch.hpp`) set to non-zero; `DS4_PICK=adaptive`.
* Per request (`ERR`): active penalties only.
* Accepted since the feature pass: pictures (`GENI`, `BGENI`), `spec=1`, `standin_floor` / `standin_mult`, `--dspark on`
  (no drafter runs), the decode stand-ins, fixed `DS4_MASK`, `STRATA_PREFILL_STANDIN`, the prompt chunk learner.
* Off with a note: look-ahead learner (refused at start), kept conversations. `BYIELD` is ignored.

## Limits of this stage

A prompt read stops the other slot's decoding until it ends. A request that moves from the control lines into the
other slot reads its prompt again. Not verified: that the CPU lane and the GPU give the same bits (with expert swaps,
which slot ran before changes where an expert is computed); compare with `--no-expert-cache`.

## Test (not yet run; needs the GPU free)

```sh
cd /root/.claude/jobs/743230e4/tmp
BIN=/home/Projects/Strata-ds-batch/build-dsv41/strata-dsv41
A=$(seq -s, 1000 1400); B=$(seq -s, 5000 5600)
run() {  # run <name> <request lines>
  (printf '%b' "$2"; sleep 600; echo QUIT) | systemd-run --scope --quiet -p MemoryMax=24G -p MemorySwapMax=0 \
    env STRATA_DS4_SLOT_KEEP=0 $BIN --serve --pack /mnt/nvme/strata-data/packs/ds41maya --eos 1 --vision off \
    --batch 2 --max-context 32768 --ssd-cache 8 --no-expert-cache --profile-readonly > $1.out 2> $1.err
}
run a    "BGEN 0 64 temperature=0 $A\n"
run b    "BGEN 1 64 temperature=0 $B\n"
run both "BGEN 0 64 temperature=0 $A\nBGEN 1 64 temperature=0 $B\n"
ids() { awk -v s=$2 '$1=="BADM"{if($2==s)print "first",t} $1=="T"{t=$2} $1=="BT"&&$2==s{print $3} $1=="BDONE"&&$2==s{print $3,$4}' $1.out; }
diff <(ids a 0) <(ids both 0) && diff <(ids b 1) <(ids both 1) && echo SAME
```

Each `run` waits the full 600 s `sleep` after the answers: watch for the `BDONE` lines, then shorten it as suits.
(Closing stdin early ends the engine while slots still decode.) For a reference without batch, run the same prompts as
`GEN 64 temperature=0 ...` with `--dspark none`, `STRATA_LA_LEARN=0 DS4_CHUNK_LEARN=0` and the same other flags.
