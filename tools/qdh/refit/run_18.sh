#!/bin/bash
# 8095 down: environment checks, a short trial, the next-word fit.  8095 is restarted however this ends.
J=/root/.claude/jobs/743230e4/tmp; Q=/home/Projects/qdh-m2m; PY=$Q/venv-tf5/bin/python; C=/home/Projects/serving/8095-control
restart() {
    echo "== restarting 8095"
    (cd $C && flock -o 8095.lock timeout 900 bash seq_step/host_start_capture.sh > $J/start8095.out 2>&1); echo "8095 start exit $?"
    curl -s -m 10 http://127.0.0.1:8095/health; echo; echo "== RUN_DONE"
}
trap restart EXIT
run() { systemd-run --scope --quiet -p MemoryMax=24G -p MemorySwapMax=0 env OMP_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 $PY -u "$@"; }
unit=$(python3 -c "import json;print(json.load(open('$C/lan_server.info'))['unit'])")
echo "== stopping 8095 ($unit)"; systemctl stop $unit.scope; sleep 10; nvidia-smi --query-gpu=memory.used --format=csv,noheader; free -g | head -2
cd $Q/refit
echo "== next-word fit, layer 18 (layer 14 from its saved map)"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
run fit.py --from18 2>&1 | grep --line-buffered -vE "Warning|warn|falling back" | tee fit18.log
