#!/bin/bash
# PROBE RUN (written 16 Dec, NOT RUN).  The 35B Unsloth HOST ALONE on 8095 answers the probe questions one by one, each with a
# 180 s cap and the thinking recorded.  It measures the server START (seconds, launch to READY: start_s.txt), then reports, per
# size level, the median tokens of the right answers, the advice (in band / too big / too small), and the trials-per-night
# estimate with the MEASURED start and the recommended level's median.
#
# Usage:  bash /root/.claude/jobs/743230e4/tmp/run_probe.sh RUN_DIR [LEVELS]
#   RUN_DIR  a NEW directory (refused when it exists: nothing is overwritten).
#   LEVELS   comma list of tiny,cheap,big (default all three: 30 items).  "cheap" alone = 10 items.
#
# What it does, in order:
#   1. checks: the probe file (written here when missing), the trial wrapper, calibrate.py, the server tree binaries
#      (TREE below: the pool-capable build the training run will use), and that RUN_DIR is new.
#   2. takes the 8095 lock (flock on tmp/8095.lock, the lock every gate script uses) and HOLDS it until the end.
#   3. stops 8095 cleanly (stop_8095.sh), then runs trial_arm.sh trial with NO STRATA_QDH_ROW (host alone): the learned-folder
#      copies and hashes, the Unsloth path exports (unset in the EXIT trap of trial_arm.sh), the config check, unbounded_ask.py
#      with the 180 s per-question cap, one server start for all items.  The start time is in trials/probe_host/start_s.txt.
#   4. copies the result to probe_results/res_probe.json (the format calibrate.py --probe-results reads) and runs
#      trial_arm.sh end: normal serving is restored and the learned state is checked (LIVE LEARNED UNCHANGED or CHANGED).
#   5. calibrate.py --probe-results (advice per level and family), then trainer.py estimate with the measured start and the
#      recommended level's median tokens.  Everything is also in RUN_DIR/probe_report.json.
#
# GPU time: each item runs to its end or to the 180 s cap; the arm total is N x 180 s (30 items: 90 min at most, 10 items:
# 30 min at most), plus one server start (measured by this run) and the restore.  Expected: most cheap items end well inside
# the cap (3K-10K tokens = 27-91 s at 110 tok/s), so the typical run is well under the cap total.

set -u
T=/root/.claude/jobs/743230e4/tmp
TRAIN=/home/Projects/hotrod/Strata-donor-gate/tools/qdh/train
VENV=/home/Projects/hotrod/Strata/.venv/bin/python
TREE=/home/Projects/hotrod/Strata-donor-pool      # the pool-capable build (build-cuda/strata + libstrata_kq.so), as the training run
CAP=180
MAXTOK=200000
RUN=${1:-}
LEVELS=${2:-tiny,cheap,big}
PROBE=$T/outcome_sets/probe_all.jsonl

if [ -z "$RUN" ]; then echo "usage: run_probe.sh RUN_DIR [LEVELS]"; exit 2; fi
if [ -e "$RUN" ]; then echo "refused: $RUN exists (nothing is overwritten)"; exit 1; fi
for f in "$TRAIN/trial_arm.sh" "$TRAIN/calibrate.py" "$TRAIN/budget.py" "$TRAIN/problems.py" "$TREE/build-cuda/strata" "$TREE/build-cuda/libstrata_kq.so" "$T/stop_8095.sh" "$VENV"; do
  [ -e "$f" ] || { echo "refused: missing $f"; exit 1; }
done
if [ ! -f "$PROBE" ]; then
  "$VENV" -I "$TRAIN/calibrate.py" --probe-out "$PROBE" || exit 1
fi
mkdir -p "$RUN/probe_results"
exec > >(tee -a "$RUN/log.txt") 2>&1
echo "probe run $(date '+%F %T'), levels $LEVELS, cap $CAP s, tree $TREE"

# the probe items of the chosen levels (one file for this run; the probe file itself is not changed)
"$VENV" -I -c "
import sys, json
sys.path.insert(0, '$TRAIN')
import problems as PB
lev = set('$LEVELS'.split(','))
items = [q for q in PB.read_jsonl('$PROBE') if q['level'] in lev]
if not items:
    raise SystemExit('no probe items for levels $LEVELS')
PB.write_jsonl(items, '$RUN/probe_items.jsonl')
print('probe items:', len(items))
" || { echo "refused: no items"; exit 1; }
N=$(wc -l < "$RUN/probe_items.jsonl")
ARM_S=$((N * CAP))

# 2. the 8095 lock, held until the end (the trial wrapper does not take it; this shell does)
exec 9> "$T/8095.lock"
flock 9
echo "8095 lock held"

finish_probe() {
  # 4. normal serving back, whatever happened above; the lock is released last
  if [ -f "$RUN/learned_ready" ]; then
    bash "$TRAIN/trial_arm.sh" end "$RUN"
  else
    echo "WARNING: no learned state was begun: normal serving was NOT restored by this script; check 8095 by hand"
  fi
  exec 9>&-
  echo "8095 lock released $(date '+%F %T')"
}
trap finish_probe EXIT

# 3. stop 8095, then the host alone (no STRATA_QDH_ROW) through the trial wrapper
bash "$T/stop_8095.sh" 9>&-
echo "stopped 8095; starting the host alone on the probe items: $N items, arm total $ARM_S s"
bash "$TRAIN/trial_arm.sh" trial probe_host none "$RUN/probe_items.jsonl" "$RUN" "$TREE" "$MAXTOK" "$CAP" "$ARM_S"
RC=$?
echo "trial exit $RC"
if [ ! -f "$RUN/trials/probe_host/res.json" ]; then
  echo "no result file: the probe did not run (see $RUN/trials/probe_host/)"
  exit 3
fi
cp -f "$RUN/trials/probe_host/res.json" "$RUN/probe_results/res_probe.json"
START=$(head -1 "$RUN/trials/probe_host/start_s.txt" 2>/dev/null)
echo "measured server start: ${START:-unknown} s ($(sed -n 2p "$RUN/trials/probe_host/start_s.txt" 2>/dev/null))"

# 5. advice and the estimate (the finish_probe trap restores serving after these lines)
if [ -z "$START" ]; then echo "no start time measured: the estimate is not printed"; exit 4; fi
"$VENV" -I "$TRAIN/calibrate.py" --probe-results "$RUN/probe_results" --probe-file "$RUN/probe_items.jsonl" \
  --start-s "$START" --hours 8 --train-k 6 --cap-s "$CAP" --out "$RUN/probe_report.json"
MED=$("$VENV" -I -c "
import json
r = json.load(open('$RUN/probe_report.json'))
rec = r.get('recommended')
print('' if rec is None else round(r['levels'][rec]))
")
if [ -z "$MED" ]; then
  echo "no right answers at any level: no estimate (the sizes must change before a training run)"
  exit 5
fi
echo "trainer.py estimate with the measured start ($START s) and the recommended median ($MED tokens):"
"$VENV" -I "$TRAIN/trainer.py" estimate --hours 8 --train-k 6 --question-cap-s "$CAP" --tokens "$MED" --start-s "$START" --lam-pairs 2
echo "probe done $(date '+%F %T'): $RUN"
