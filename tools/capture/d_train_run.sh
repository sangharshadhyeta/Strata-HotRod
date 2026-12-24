#!/bin/bash
# d_train_run.sh - the idle trainer for the capture ring's D records (router samples).
# Recovers the full router input x from the top-32 logits via the model's own router matrix (W = ffn_gate_inp.weight),
# then trains the early-routing look-ahead predictor (LAM2, hidden=n_embd) the engine loads via STRATA_LA_MODEL.
# Read-only over the ring; safe while 8095 serves.  Re-run as the ring grows to improve agreement.
set -euo pipefail
T=/home/Projects/hotrod/Strata-living-model
PY=/home/Projects/hotrod/Strata/.venv/bin/python
CAP=/mnt/nvme/strata-data/capture
GGUF=/mnt/nvme/strata-data/models/qwen4-35b-a3b-heretic-v3-gsq-rco/Qwen4-35B-A3B-Uncensored-Heretic-v3-UD-Q4_K_XL-00001-of-00002.gguf
LEARNED=/home/Projects/serving/qwen4-heretic-pack/learned
FP="${1:-8d0862aabcc46138}"          # the model's session fingerprint; keys the LAM2 file
OUT="$LEARNED/d-train-x-lam.bin"     # the STRATA_LA_MODEL file (distinct from the published LAL1 la_learn model)

"$PY" "$T/tools/capture/d_train_x.py" --gguf "$GGUF" --capture "$CAP" --lead 1 --holdout 5 \
  --model-fp "$FP" --out "$OUT"

echo "wrote $OUT (identity $FP)"
ls -la "$OUT"