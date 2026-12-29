#!/bin/bash
# 8095 down: environment checks, a short trial, the next-word fit.  8095 is restarted however this ends.
J=/root/.claude/jobs/743230e4/tmp; Q=/home/Projects/qdh-m2m; PY=$Q/venv-tf5/bin/python; C=/home/Projects/serving/8095-control
restart() {
    echo "== restarting 8095"
    (cd $C && flock -o 8095.lock timeout 900 bash seq_step/host_start_capture.sh > $J/start8095.out 2>&1); echo "8095 start exit $?"
    curl -s -m 10 http://127.0.0.1:8095/health; echo; echo "== RUN_DONE"
}
[ "$(ss -Htn state established '( sport = :8095 )' | wc -l)" = 0 ] || { echo "THINK_FAILED: 8095 busy, not touching it"; exit 1; }
trap restart EXIT
run() { systemd-run --scope --quiet -p MemoryMax=24G -p MemorySwapMax=0 env OMP_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 $PY -u "$@"; }
unit=$(python3 -c "import json;print(json.load(open('$C/lan_server.info'))['unit'])")
echo "== stopping 8095 ($unit)"; systemctl stop $unit.scope; sleep 10; nvidia-smi --query-gpu=memory.used --format=csv,noheader; free -g | head -2
cd $Q/refit
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "== short trial"
run fit_think.py --smoke 2>&1 | grep --line-buffered -vE "Warning|warn|falling back|donor experts" | tee think_smoke.log
grep -q "finished" think_smoke.log || { echo "THINK_FAILED: trial"; exit 1; }
echo "== full fit, layer 14, starting from the old map"
run fit_think.py 2>&1 | grep --line-buffered -vE "Warning|warn|falling back" | tee think.log
grep -q "finished" think.log || echo "THINK_FAILED: full fit"
