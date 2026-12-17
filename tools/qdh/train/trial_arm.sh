#!/bin/bash
# Outcome trainer, GPU part: one trial on 8095 (the 35B host with one donor-pool spec, or host alone), or the run's end.
#
#   trial_arm.sh trial TAG SPEC|none QFILE RUN TREE MAXTOK PER_Q_S ARM_S
#       starts the 35B host with STRATA_QDH_ROW=SPEC (or without it for 'none': the baseline), checks the live config,
#       runs the questions with the streaming client (gate/unbounded_ask.py, 10-minute limit per question), stops the
#       server again.  Output: RUN/trials/TAG/ (res.json, cfg_unbounded.txt, logs).  Exit 0 when res.json was written.
#   trial_arm.sh end RUN
#       once, when the run stops: the open arm (if any) is stopped, the learned state is checked, normal serving is
#       restored, the verdict is printed.  Does nothing when no trial ever ran (the server is then left as it is).
#
# Everything the gate scripts do for the 35B host is reused from ../gate/common.sh: the learned-state copies and their
# hashes (learned_begin, learned_end), the config guard (make_qwen4_cfg.py, check35), start35, stop_server, restore_serving.
# LOCK: the trainer (trainer.py) holds the 8095 lock with flock for the whole run, so this script does not take it
# (take_lock and gpu_done are replaced below; a second flock on the same file would wait forever).
# Learned state (owner's rule, 15 Dec): learned_begin runs once per run directory (the first trial); later trials reuse
# its copies (RUN/learned_host, RUN/pack_host, RUN/variant35.json) and the same hash files.

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
GATE=$(cd "$HERE/../gate" && pwd)
. "$GATE/common.sh"
take_lock() { LOCK_HELD=1; GPU_DONE=0; }
cleanup_extra() { :; }

MODE=$1
if [ "$MODE" = end ]; then
  RUN=$2
  OUT=$RUN
  CACHE_BK="$RUN/prompt_cache_host_backup"
  CACHE_DIRTY=1
  LOCK_HELD=1
  ARM_OPEN=1
  if [ ! -f "$RUN/learned_ready" ]; then
    echo "end: no trial ever ran in $RUN; the server is left as it is"
    exit 0
  fi
  LEARNED_BEGUN=1
  gpu_done
  echo "end: done"
  exit 0
fi

if [ "$MODE" != trial ]; then echo "usage: trial_arm.sh trial|end ..."; exit 2; fi
TAG=$2; SPEC=$3; QFILE=$4; RUN=$5; TREE=$6; MAXTOK=$7; PER_Q=$8; ARM_S=$9
OUT=$RUN
CACHE_BK="$RUN/prompt_cache_host_backup"
D=$RUN/trials/$TAG
mkdir -p "$D"
stamp "trial $TAG: spec $SPEC, tree ${TREE:-serving}, max tokens $MAXTOK, per question $PER_Q s, arm $ARM_S s"

# the 35B host's Unsloth paths for the generator (as queue_hard5_unbounded.sh)
export Q4_GGUF=/home/Projects/models/qwen4-35b-a3b-unsloth-v31/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
export Q4_NAME=qwen4-35b-a3b-ud-q4_k_xl RT_PROFILE_DIR=/mnt/nvme/qwen4-pack/learned
trap 'unset Q4_GGUF Q4_NAME RT_PROFILE_DIR' EXIT

if [ ! -f "$RUN/learned_ready" ]; then
  stop_server
  if ! learned_begin; then stamp "learned_begin refused: no trial runs"; exit 2; fi
  touch "$RUN/learned_ready"
else
  LEARNED_BEGUN=1
fi

if [ "$SPEC" = none ]; then
  envjson STRATA_LEARN_PROFILE=0 STRATA_LA_LEARN=0 > "$T/q4_extra_env.json"
else
  envjson STRATA_LEARN_PROFILE=0 STRATA_LA_LEARN=0 STRATA_QDH_ROW="$SPEC" > "$T/q4_extra_env.json"
fi

T_START0=$(date +%s.%N)
start35 "$TREE" "$TAG"
T_START1=$(date +%s.%N)
# the server start: seconds from the start call to READY (includes the config generation and the checks of start35,
# a few seconds more than the bare launch); written for the budget (calibrate.py --probe-results --start-s)
awk -v a="$T_START0" -v b="$T_START1" -v r="$READY_OK" 'BEGIN{printf "%.1f\n", b-a}' > "$D/start_s.txt"
echo "ready $READY_OK" >> "$D/start_s.txt"
stamp "trial $TAG: server start $(head -1 "$D/start_s.txt") s, ready $READY_OK"
RC=3
if [ "$READY_OK" = 1 ] && "$VENV_PY" -I "$HERE/cfg_check.py" "$T/lan_cfg.json" "$MAXTOK" > "$D/cfg_unbounded.txt" 2>&1; then
  "$VENV_PY" -I "$GATE/unbounded_ask.py" --url http://127.0.0.1:8095 --api-key "$KEY" \
    --questions "$QFILE" --arm "$TAG" --out "$D/res.json" \
    --max-tokens "$MAXTOK" --per-question-s "$PER_Q" --arm-s "$ARM_S" --timeout 14400 \
    --progress-s 60 --end-wait-s 120 --engine-out "$T/lan_server.out" --engine-log "$SERVER_LOG"
  RC=$?
  stamp "trial $TAG: client exit $RC"
else
  cat "$D/cfg_unbounded.txt" 2>/dev/null
  stamp "trial $TAG: not run (server not ready or live config not the unbounded one)"
  "$VENV_PY" -I "$GATE/unbounded_ask.py" --questions "$QFILE" --arm "$TAG" --out "$D/res.json" \
    --engine-out "$T/lan_server.out" --engine-log "$SERVER_LOG" --not-run-reason "the server did not start or its config did not match"
fi
tail -n +$((LOGN + 1)) "$SERVER_LOG" 2>/dev/null | grep -a -E "strata qdh|generated in" > "$D/engine_lines.txt"
cp -f "$RUN/start_$TAG.txt" "$D/" 2>/dev/null
stop_server
[ -f "$D/res.json" ] && exit 0
exit $RC
