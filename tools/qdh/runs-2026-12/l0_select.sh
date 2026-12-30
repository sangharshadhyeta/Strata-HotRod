#!/bin/bash
# Layer 0 donor selection (QDH, donor-gate tree). Question: does ONE donor expert (QFN, layer 0, weight 0.1, translated by the
# existing align1 layer-0 maps) beside the 35B host's top-8 at host layer 0 lower the loss on held-out text, and do the donor
# experts its own router picks on discovery text beat random ones?  No training: a fixed row per arm.
#
# Arms (same five texts of the quant yardstick, scored through the decode windows; one engine per arm):
#   A0            no row (the reference)
#   B_f37         spec f as is (donor expert 37)
#   C1..C8        the top-8 donor experts by the donor's own layer-0 router picks on the recorded discovery text (rule, fixed before any scoring text)
#   D1..D8        8 seeded random donor experts (not in C)
#   E_perm_e<b>   the permuted-map control (spec g) on the best C expert b, chosen on the selection part only (code + docs)
# Held-out part = english, multilingual, agent (reported). Engine time: about 19 engine starts; see timing.txt.
#
# Usage: l0_select.sh            (takes the 8095 lock, stops 8095, runs the arms, restores 8095 as gate_check2.sh does)
#        l0_select.sh --dry-run  (writes the specs and the config under OUT, prints the plan; no lock, no engine, 8095 untouched)
set -u
T=/root/.claude/jobs/743230e4/tmp
OUT=/mnt/nvme/strata-data/qdh/l0_select
PREP=$T/l0_select_prep.py
READ=$T/l0_select_read.py
PY_PREP=/home/Projects/hotrod/Strata/.venv/bin/python   # numpy (the QDH recorder's reader)
PY=/usr/bin/python3                                     # the scorer, as in gate_check2.sh
Q=/home/Projects/hotrod/Strata-q4/tools/quant_quality.py
IDS=/home/Projects/hotrod/Strata-q4/data/quant_quality/v1/set.ids.json
ROW2=/mnt/nvme/strata-data/qdh/row2
SPEC_F=$ROW2/spec_f_fixed_w01.spec
WRAP="systemd-run --scope -q -p MemoryMax=29G -p MemorySwapMax=0"
DRY=0; [ "${1:-}" = "--dry-run" ] && DRY=1

mkdir -p "$OUT/arms" "$OUT/specs"
LOG=$OUT/progress.txt
say() { echo "$(date +%H:%M:%S) $*" | tee -a "$LOG"; }

if [ $DRY = 0 ]; then
  exec 9> $T/8095.lock; flock 9          # the 8095 lock, as gate_check2.sh
fi

# the packs' small learned-state files: the engine rewrites online-tune.txt at exit (seen 16 Dec 01:43, after a scorer run), so they
# are saved here and put back before 8095 starts again; the donor pack and the host pack are otherwise read only
PACK_FILES="/mnt/nvme/qwen4-pack/ud-q4_k_xl/online-tune.txt /mnt/nvme/strata-data/packs/q4kxl/online-tune.txt /mnt/nvme/strata-data/packs/q4kxl/prefill-chunk.txt"
if [ $DRY = 0 ]; then
  mkdir -p $OUT/pack_state_before
  for f in $PACK_FILES; do cp -p "$f" "$OUT/pack_state_before/$(echo "$f" | tr / _)"; done
fi

restored=0
stopped=0
restore() {   # the serving config back, exactly as gate_check2.sh does (once; the 8095 stop only when this run stopped it)
  [ $DRY = 1 ] && return
  [ $restored = 1 ] && return
  restored=1
  for f in $PACK_FILES; do
    b="$OUT/pack_state_before/$(echo "$f" | tr / _)"
    if [ -f "$b" ] && ! cmp -s "$b" "$f"; then cp -p "$b" "$f"; say "put back $f (the scorer had rewritten it)"; fi
  done
  if [ $stopped = 1 ]; then   # only when this run stopped 8095; the serving files as they were before the run
    command cp -f $OUT/q4_variant.before.json $T/q4_variant.json
    command cp -f $OUT/q4_extra_env.before.json $T/q4_extra_env.json
    Q4_NOFLAG=1 bash $T/start_8095_q4model.sh > $OUT/restore.txt 2>&1
    say "8095 restored: $(head -1 $OUT/restore.txt | cut -c1-30)"
  fi
  flock -u 9
}
trap restore EXIT

# 1. discovery (the donor's own router picks, recorded text only), the choices, the spec files, the config
if [ $DRY = 0 ] || [ ! -f $OUT/choices.json ]; then
  if [ $DRY = 1 ]; then say "dry run: discovery not run (it reads the 4.3 GB recording); plan only"; else
    $PY_PREP $PREP discover --out $OUT || { say "discovery failed"; exit 1; }
    say "discovery done"
  fi
fi
if [ -f $OUT/choices.json ]; then
  RULE=$($PY -c "import json;print(' '.join(map(str,json.load(open('$OUT/choices.json'))['rule_experts'])))")
  RAND=$($PY -c "import json;print(' '.join(map(str,json.load(open('$OUT/choices.json'))['random_experts'])))")
  EXPERTS=$(echo $RULE $RAND | tr ' ' ',')
  $PY_PREP $PREP specs --out $OUT --experts "$EXPERTS" || exit 1
  $PY_PREP $PREP cfg --out $OUT || exit 1
else
  say "no choices.json yet: the spec and config steps run after discovery"
  RULE=""; RAND=""
fi

if [ $DRY = 1 ]; then
  say "plan (dry run): A0 no row; B_f37 spec f; C = rule experts [$RULE]; D = random experts [$RAND]; then pick on the selection part and E_perm on the best C"
  say "dry run: specs and config written under $OUT; no engine, no lock, no stop of 8095"
  exit 0
fi

# 2. the arms: one scorer run each (engine start, five texts through the decode windows, a copy of the config)
run_arm() {   # name, spec path ("" = no row)
  local A=$1 S=$2 D=$OUT/arms/$1 t0 rc
  mkdir -p $D
  t0=$(date +%s)
  if [ -n "$S" ]; then ENV="STRATA_QDH_ROW=$S"; else ENV="STRATA_QDH_ROW="; fi
  $PY $Q run --config $OUT/cfg.json --ids $IDS --out $D/run.tsv --wrap "$WRAP" --env "$ENV" > $D/scorer.log 2>&1
  rc=$?
  echo "$A rc=$rc secs=$(( $(date +%s) - t0 )) spec=${S:-none}" >> $OUT/timing.txt
  say "arm $A done rc=$rc ($(( $(date +%s) - t0 )) s)"
  return $rc
}

command cp -f $T/q4_variant.json $OUT/q4_variant.before.json
command cp -f $T/q4_extra_env.json $OUT/q4_extra_env.before.json
say "stopping 8095"
bash $T/stop_8095.sh > /dev/null 2>&1
stopped=1

run_arm A0 ""
run_arm B_f37 "$SPEC_F"
for e in $RULE; do run_arm C_e$e $OUT/specs/fixed_e$e.spec; done
for e in $RAND; do run_arm D_e$e $OUT/specs/fixed_e$e.spec; done

# 3. the pick (selection part only), then the permuted-map control on it
ARMS_C=$(for e in $RULE; do echo -n "C_e$e,"; done | sed 's/,$//')
if $PY_PREP $PREP pick --out $OUT --ref A0 --arms "$ARMS_C"; then
  BEST=$($PY -c "import json;print(json.load(open('$OUT/best.json'))['best'].split('_e')[1])")
  say "pick done: C_e$BEST (selection part only)"
  $PY_PREP $PREP specs --out $OUT --experts "$BEST" --permuted "$BEST" > /dev/null
  run_arm E_perm_e$BEST $OUT/specs/perm_e$BEST.spec
else
  say "pick failed: the permuted control is not run"
fi

# 4. the reading (only reads the arm folders)
$PY -I $READ $OUT > /dev/null 2>&1 && say "results: $OUT/results.txt"
say "all arms done"
# the restore runs from the EXIT trap
