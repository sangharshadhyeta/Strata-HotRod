#!/bin/bash
# d089 hybrid repeat, 10 runs per arm (QUEUED, written 15 Dec, NOT started by its author).
# Reproduces tools/qdh/gate/panel_repeat.sh as it ran for small/d089_rep5 (15 Dec; blocks off:3 on:3 off:2 on:2 = 5 runs per arm),
# with 10 runs per arm.
#
# Blocks: 10 blocks of two arms x one run each: "off" then "on", so 20 arm-runs in all, each arm-run in its OWN server start.
#   Why one start per run: in the rep5 blocks requests 2..n reused the prompt prefix of request 1 (engine_b1_off.txt: "56 reused"),
#   so later runs were not independent of the first. With one request per start the prompt cache is empty for every run
#   (cache_clear_35 runs at each start), and the off/on alternation spreads any drift over the whole series.
#   Cost: 20 starts instead of 4 (about 20 s each, measured from the rep5 log).
#
# Usage:  bash /root/.claude/jobs/743230e4/tmp/queue_d089_more.sh
#         env (optional): QID=d089  SPEC=<row spec, default spec f>  RUNS=10 (blocks)
# Output: /mnt/nvme/strata-data/qdh/gate/small/d089_rep10/  (the script refuses to run when that folder exists: nothing is overwritten)
#         res_<tag>_1.json (full answer and reasoning), research_<tag>_1.log, engine_<tag>.txt, qdh_<on tag>.txt, log.txt, DONE
# Learned state: copies (learned_begin in common.sh); the live folders are hashed before and after (LIVE LEARNED verdict in log.txt).
# 8095: lock $T/8095.lock (take_lock in common.sh = exec 9> + flock 9) from the start to gpu_done; normal serving is restored at the end.
#
# Expected GPU time: about 15-25 min (20 starts of about 20 s + 20 requests of 25-35 s; the rep5 run took 6 min 55 s for 4 starts + 10 requests).
#
# Procedure, as in panel_repeat.sh:
#   - common.sh from the same tree as the rep5 run (Strata-qdh-run), so STAGE, panel.jsonl, research_run.py and start35 are the same.
#   - stop 8095, learned_begin (hashes, copies of learned folders, pack farms, prompt cache backup, variant35.json)
#   - question d089 written to $OUT/q.jsonl from the panel
#   - per arm: env JSON (STRATA_LEARN_PROFILE=0, STRATA_LA_LEARN=0, +STRATA_QDH_ROW for on), start35 with the stage binary,
#     research_run (--max-tokens 6000 --split all), engine lines, switch check (on arm), stop_8095
#   - finish (EXIT trap, common.sh gpu_done): arm stopped, prompt cache restored, live hashes before and after, serving restored.

HERE=/home/Projects/hotrod/Strata-qdh-run/tools/qdh/gate
QDH=/mnt/nvme/strata-data/qdh
SPEC=${SPEC:-/mnt/nvme/strata-data/qdh/row2/spec_f_fixed_w01.spec}
QID=${QID:-d089}
RUNS=${RUNS:-10}
REP=1          # one request per server start

# checks that touch nothing (before the lock, before any server is stopped)
if [ -e "$QDH/gate/small/${QID}_rep10" ]; then
  echo "refused: $QDH/gate/small/${QID}_rep10 exists (nothing is overwritten; move it aside by hand first)"; exit 1
fi
[ -f "$SPEC" ] || { echo "refused: no row spec at $SPEC"; exit 1; }

. "$HERE/common.sh"
take_lock                     # exec 9> "$T/8095.lock"; flock 9   (the 8095 lock, held until gpu_done)
setup_out "small/${QID}_rep10"
# 15 Dec: 8095's defaults now point at the RCO file; this test is the 35B Unsloth host, so the generator gets the Unsloth paths
export Q4_GGUF=/home/Projects/models/qwen4-35b-a3b-unsloth-v31/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
export Q4_NAME=qwen4-35b-a3b-ud-q4_k_xl RT_PROFILE_DIR=/mnt/nvme/qwen4-pack/learned
trap 'unset Q4_GGUF Q4_NAME RT_PROFILE_DIR; finish' EXIT
cleanup_extra() { :; }

[ -x "$BIN_STAGE/build-cuda/strata" ] || { stamp "no stage binary: $BIN_STAGE/build-cuda/strata"; exit 1; }
stamp "stage binary: $BIN_STAGE/build-cuda/strata ; spec: $SPEC ; runs per arm: $RUNS"
stop_server
learned_begin

"$VENV_PY" -I - "$STAGE/data/qdh_panel/panel.jsonl" "$QID" "$OUT/q.jsonl" <<'EOF'
import json, sys
src, qid, dst = sys.argv[1:4]
for line in open(src):
    q = json.loads(line)
    if q["id"] == qid:
        open(dst, "w").write(json.dumps(q) + "\n")
        print("question", qid, q.get("category"), q.get("difficulty"), "expected", q.get("answer"))
        break
else:
    raise SystemExit("no such question " + qid)
EOF
[ $? -eq 0 ] || { stamp "question file failed"; exit 1; }

N=0
for B in $(seq 1 "$RUNS"); do
  for ARM in off on; do
    N=$((N + 1)); TAG="b${N}_$ARM"
    if [ "$ARM" = on ]; then
      envjson STRATA_LEARN_PROFILE=0 STRATA_LA_LEARN=0 STRATA_QDH_ROW="$SPEC" > "$T/q4_extra_env.json"
    else
      envjson STRATA_LEARN_PROFILE=0 STRATA_LA_LEARN=0 > "$T/q4_extra_env.json"
    fi
    stamp "block $TAG (run $B of $RUNS, $REP request)"
    start35 "$BIN_STAGE" "$TAG"
    if [ "$READY_OK" = 1 ]; then
      for i in $(seq 1 $REP); do
        "$VENV_PY" -I "$STAGE/tools/research_run.py" --url http://127.0.0.1:8095 --api-key "$KEY" \
          --questions "$OUT/q.jsonl" --max-tokens 6000 --split all --json "$OUT/res_${TAG}_$i.json" > "$OUT/research_${TAG}_$i.log" 2>&1
        stamp "research_run $TAG #$i exit $?"
      done
      tail -n +$((LOGN + 1)) "$SERVER_LOG" 2>/dev/null | grep -a -E "strata qdh|generated in" > "$OUT/engine_$TAG.txt"
      # switch check AFTER the request: the row line is written at the first request (a check before it reports a false NOT APPLIED)
      if [ "$ARM" = on ]; then
        switch_check "$TAG" || true
      else
        stamp "off arm ($TAG): qdh lines in the engine log: $(grep -a -c 'strata qdh' "$OUT/engine_$TAG.txt")"
      fi
      stop_server
    else
      stamp "block $TAG not run: the server did not start"
    fi
  done
done
stamp "repeat test done ($N arm-runs)"
# gpu_done (finish): arm stopped, prompt cache restored, live learned state checked, normal serving restored, lock released
