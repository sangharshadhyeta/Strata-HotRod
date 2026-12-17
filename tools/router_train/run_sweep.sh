#!/bin/bash
# Leak-free sweep: settings cv5 (5 texts, leave-one-text-out) and mix (5 texts + attn1 texts), 5 folds x 3 seeds x windows 1, 4, 8.
# Each configuration trains the attention model and the x-only model (sweep.py). One process at a time (RAM).
set -u
REPO=/home/Projects/hotrod/Strata-router-train
DATA=/mnt/nvme/strata-data/qdh/router/train
OUT=$DATA/sweep
PY=/usr/bin/python3
LIM="systemd-run --scope -q -p MemoryMax=2500M -p MemorySwapMax=0 nice -n 10 env OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES="
mkdir -p "$OUT"
cd "$REPO" || exit 1
for S in cv5 mix; do
  for W in 4 8 1; do
    for F in 0 1 2 3 4; do
      for SEED in 0 1 2; do
        echo "=== START setting=$S fold=$F seed=$SEED window=$W $(date -Is)"
        $LIM $PY tools/router_train/sweep.py --setting $S --fold $F --seed $SEED --window $W --max-steps 20000
        echo "=== END setting=$S fold=$F seed=$SEED window=$W exit=$? $(date -Is)"
      done
    done
  done
done
echo "=== SWEEP DONE $(date -Is)"
