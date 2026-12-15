#!/bin/bash
# Sequential training of the window chooser: W=4 (verify window), W=8 (SSD prefetch lead), W=1; each with and without the attention
# window (the x-only baseline). One process at a time (RAM); each run stops on early stop or after --hours; then the test evaluation.
# Usage: nohup /bin/bash tools/router_train/run_all.sh >> /mnt/nvme/strata-data/qdh/router/train/train.log 2>&1 &
set -u
REPO=/home/Projects/hotrod/Strata-router-train
DATA=/mnt/nvme/strata-data/qdh/router/train
PY=/usr/bin/python3
LIM="systemd-run --scope -q -p MemoryMax=2500M -p MemorySwapMax=0 nice -n 10 env OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES="
cd "$REPO" || exit 1
for W in 4 8 1; do
  for NOA in "" "--no-attn"; do
    echo "=== START window=$W ${NOA:-attention} $(date -Is)"
    $LIM $PY tools/router_train/train.py --window $W $NOA --hours 1.0 --eval-every 500 --log-every 100 --ckpt-every 2000 --patience 12
    echo "=== END window=$W ${NOA:-attention} exit=$? $(date -Is)"
  done
  echo "=== EVAL window=$W $(date -Is)"
  $LIM $PY tools/router_train/eval.py --window $W --split test
  $LIM $PY tools/router_train/eval.py --window $W --split val
done
echo "=== ALL DONE $(date -Is)"
