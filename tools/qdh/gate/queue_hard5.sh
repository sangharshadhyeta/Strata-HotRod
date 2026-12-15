#!/bin/bash
# Hybrid (35B host + donor) on the five hard questions that were unfinished in EVERY arm of the 12-question test
# (small/hard12, 15 Dec): d081 d082 d083 d091 d133 (big-integer, modular, counting). QUEUED, written 15 Dec, NOT started by its author.
#
# Arms, one server start each, in this order: off1, f, pert, pool, off2
#   off1 : donor row off
#   f    : spec f  (fixed donor expert 37 into host layer 0, weight 0.1; the same spec as hard12's "on" arm)
#   pert : spec g  (PERTURBATION ONLY: spec f with bwd_W row-permuted, row2/perturb/a00_b00_bwd_W_rowperm.npy; the same size
#          and spectrum, no donor information; the same switch check as f: the row line must appear)
#   pool : spec v3 (row2/spec_pool5_w01.spec: donor POOL, pick router, five fitted pairs, pool_ram_mib 512, weight 0.1),
#          run by the donor-pool build BIN_POOL (default /home/Projects/hotrod/Strata-donor-pool/build-cuda/strata)
#   off2 : donor row off again (noise floor, as in hard12)
# Every arm: MAXTOK 12000 (default), research_run.py --split all, the panel questions above, one request per question.
#
# POOL CHECK (before the pool arm's full run): the pool row opens at the first request, so a one-token PROBE request
#   (a fixed short question, --max-tokens 1, written to $OUT/probe_q.txt) runs first; then the engine log since the start
#   is read: "strata qdh: donor pool on layer" = opened; "STRATA_QDH_ROW refused" or "donor pool on layer N is off" = POOL REFUSED.
#   POOL REFUSED (or no pool line), or a missing BIN_POOL / spec / libstrata_kq.so, records POOL SKIPPED in
#   $OUT/POOL_STATUS.txt and skips the pool arm (it is NOT run as an off arm); the queue continues with off2.
#
# Usage:  bash /root/.claude/jobs/743230e4/tmp/queue_hard5.sh
#         env (optional): BIN_POOL=<path to the pool build's strata binary>  MAXTOK=12000
# Output: /mnt/nvme/strata-data/qdh/gate/small/hard5_pool/ (refused when it exists: nothing is overwritten)
#         res_<arm>.json (full answers and reasoning), research_<arm>.log, engine_<arm>.txt, qdh_<arm>.txt, pool_counters.txt,
#         read_hard_tokens.txt (the thinking/answer token reader, run at the end; offline), log.txt, DONE.
# Learned state: copies (learned_begin in common.sh); live folders hashed before and after (LIVE LEARNED verdict in log.txt).
# 8095: lock $T/8095.lock (take_lock) around the GPU part only; gpu_done restores normal serving at the end.
# 35B host: the Unsloth paths are exported for the generator (15 Dec: 8095's defaults point at the RCO file) and unset in the
#   EXIT trap before the serving restore, as in queue_d089_more.sh.
#
# Expected GPU time (from the hard12 timings: each unfinished question runs the full 12,000 tokens):
#   5 arms (off1, f, pert, pool, off2) x 5 questions at up to 12,000 tokens: about 110 s per unfinished question at ~110 tok/s,
#   so about 9 min per arm, plus a server start (~20 s) per arm and the pool probe: about 50 min in all with all five arms.
#   (hard12 timings: off1 105-131 tok/s, on 99-120 tok/s.)

HERE=/home/Projects/hotrod/Strata-donor-pool/tools/qdh/gate
QDH=/mnt/nvme/strata-data/qdh
SPEC_F=$QDH/row2/spec_f_fixed_w01.spec
SPEC_POOL=$QDH/row2/spec_pool5_w01.spec
SPEC_PERT=$QDH/row2/spec_g_perturb_w01.spec
PERT_NPY=$QDH/row2/perturb/a00_b00_bwd_W_rowperm.npy
BIN_POOL=${BIN_POOL:-/home/Projects/hotrod/Strata-donor-pool/build-cuda/strata}
POOL_TREE=$(dirname "$(dirname "$BIN_POOL")")      # start35 copies $Q4TREE/build-cuda/{strata,libstrata_kq.so}
IDS="d081 d082 d083 d091 d133"
MAXTOK=${MAXTOK:-12000}
OUTNAME=small/hard5_pool

# checks that touch nothing (before the lock, before any server is stopped)
if [ -e "$QDH/gate/$OUTNAME" ]; then
  echo "refused: $QDH/gate/$OUTNAME exists (nothing is overwritten; move it aside by hand first)"; exit 1
fi
[ -f "$HERE/common.sh" ] || { echo "refused: no common.sh at $HERE"; exit 1; }
[ -f "$SPEC_F" ] || { echo "refused: no row spec at $SPEC_F"; exit 1; }
[ -f "$SPEC_PERT" ] || { echo "refused: no perturbation spec at $SPEC_PERT"; exit 1; }
[ -f "$PERT_NPY" ] || { echo "refused: no permuted bwd_W at $PERT_NPY"; exit 1; }
POOL_READY=1
[ -f "$SPEC_POOL" ] || POOL_READY=0
[ -x "$BIN_POOL" ] || POOL_READY=0
[ -f "$POOL_TREE/build-cuda/libstrata_kq.so" ] || POOL_READY=0

. "$HERE/common.sh"
take_lock                     # exec 9> "$T/8095.lock"; flock 9   (the 8095 lock, held until gpu_done)
setup_out "$OUTNAME"
# 15 Dec: 8095's defaults now point at the RCO file; this test is the 35B Unsloth host, so the generator gets the Unsloth paths
export Q4_GGUF=/home/Projects/models/qwen4-35b-a3b-unsloth-v31/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
export Q4_NAME=qwen4-35b-a3b-ud-q4_k_xl RT_PROFILE_DIR=/mnt/nvme/qwen4-pack/learned
trap 'unset Q4_GGUF Q4_NAME RT_PROFILE_DIR; finish' EXIT
cleanup_extra() { :; }

stamp "pool binary: $BIN_POOL (ready: $POOL_READY) ; tree $POOL_TREE ; spec f: $SPEC_F ; pert spec: $SPEC_PERT ; pool spec: $SPEC_POOL ; max tokens $MAXTOK"
stop_server
learned_begin

"$VENV_PY" -I - "$STAGE/data/qdh_panel/panel.jsonl" "$OUT/q.jsonl" $IDS <<'EOF'
import json, sys
src, dst, ids = sys.argv[1], sys.argv[2], sys.argv[3:]
by = {}
for line in open(src):
    q = json.loads(line); by[q["id"]] = q
missing = [i for i in ids if i not in by]
if missing:
    raise SystemExit("missing questions: " + " ".join(missing))
with open(dst, "w") as f:
    for i in ids:
        f.write(json.dumps(by[i]) + "\n")
print("questions:", len(ids), " ".join(ids))
EOF
[ $? -eq 0 ] || { stamp "question file failed"; exit 1; }

pool_check() {   # pool_check TAG: sets POOL_OK=1 when the pool row opened since the start, 0 otherwise (refused or no line)
  tail -n +$((LOGN + 1)) "$SERVER_LOG" 2>/dev/null | grep -a 'strata qdh' > "$OUT/qdh_$1.txt"
  if grep -a -q -E 'refused|is off' "$OUT/qdh_$1.txt"; then
    POOL_OK=0
    stamp "POOL REFUSED ($1): $(grep -a -m1 -E 'refused|is off' "$OUT/qdh_$1.txt")"
  elif grep -a -q 'strata qdh: donor pool on layer' "$OUT/qdh_$1.txt"; then
    POOL_OK=1
    stamp "pool opened ($1): $(grep -a -m1 'strata qdh: donor pool on layer' "$OUT/qdh_$1.txt")"
  else
    POOL_OK=0
    stamp "POOL NOT OPEN ($1): no 'donor pool on layer' line in $SERVER_LOG since the start"
  fi
}

pool_capture() {   # the engine's pool counters (cumulative since open) into the result directory; read after the server stops too
  tail -n +$((LOGN + 1)) "$SERVER_LOG" 2>/dev/null | grep -a 'strata qdh pool' > "$OUT/pool_counters.txt"
  stamp "pool counters: $OUT/pool_counters.txt ($(wc -l < "$OUT/pool_counters.txt") lines)"
}

for A in off1 f pert pool off2; do
  if [ "$A" = pool ] && [ "$POOL_READY" != 1 ]; then
    echo "POOL SKIPPED (no pool binary, spec or libstrata_kq.so: BIN_POOL=$BIN_POOL)" > "$OUT/POOL_STATUS.txt"
    stamp "POOL SKIPPED: $BIN_POOL is not ready; arm pool is not run; continuing"
    continue
  fi
  case $A in
    f)    envjson STRATA_LEARN_PROFILE=0 STRATA_LA_LEARN=0 STRATA_QDH_ROW="$SPEC_F" > "$T/q4_extra_env.json" ;;
    pert) envjson STRATA_LEARN_PROFILE=0 STRATA_LA_LEARN=0 STRATA_QDH_ROW="$SPEC_PERT" > "$T/q4_extra_env.json" ;;
    pool) envjson STRATA_LEARN_PROFILE=0 STRATA_LA_LEARN=0 STRATA_QDH_ROW="$SPEC_POOL" > "$T/q4_extra_env.json" ;;
    *)    envjson STRATA_LEARN_PROFILE=0 STRATA_LA_LEARN=0 > "$T/q4_extra_env.json" ;;
  esac
  stamp "arm $A"
  if [ "$A" = pool ]; then TREE="$POOL_TREE"; else TREE="$BIN_STAGE"; fi
  start35 "$TREE" "$A"
  if [ "$READY_OK" != 1 ]; then
    stamp "arm $A not run: the server did not start"
    continue
  fi

  if [ "$A" = pool ]; then
    printf 'Reply with the single digit 7.\n' > "$OUT/probe_q.txt"
    "$VENV_PY" -I "$STAGE/tools/research_run.py" --url http://127.0.0.1:8095 --api-key "$KEY" \
      --questions "$OUT/probe_q.txt" --max-tokens 1 --split all --json "$OUT/res_pool_probe.json" > "$OUT/research_pool_probe.log" 2>&1
    stamp "probe request (pool arm) exit $?"
    pool_check pool_probe
    if [ "$POOL_OK" != 1 ]; then
      echo "POOL SKIPPED (refused: see qdh_pool_probe.txt)" > "$OUT/POOL_STATUS.txt"
      stamp "POOL SKIPPED: the pool row was refused; arm pool is not run as an off arm; continuing with off2"
      stop_server
      continue
    fi
    echo "POOL OPEN" > "$OUT/POOL_STATUS.txt"
  fi

  "$VENV_PY" -I "$STAGE/tools/research_run.py" --url http://127.0.0.1:8095 --api-key "$KEY" \
    --questions "$OUT/q.jsonl" --max-tokens $MAXTOK --split all --json "$OUT/res_$A.json" > "$OUT/research_$A.log" 2>&1
  stamp "research_run $A exit $?"
  tail -n +$((LOGN + 1)) "$SERVER_LOG" 2>/dev/null | grep -a -E "strata qdh|generated in" > "$OUT/engine_$A.txt"
  # switch check AFTER the request: the row line is written at the first request (a check before it reports a false NOT APPLIED)
  if [ "$A" = off1 ] || [ "$A" = off2 ]; then
    stamp "off arm ($A): qdh lines in the engine log: $(grep -a -c 'strata qdh' "$OUT/engine_$A.txt")"
  elif [ "$A" = f ] || [ "$A" = pert ]; then
    switch_check "$A" || true
  else
    pool_check "$A" || true
  fi
  stop_server
  if [ "$A" = pool ]; then pool_capture; fi
done

stamp "hard5 done"
# the reader (offline, no server): thinking and answer tokens, tok/s, the last 300 characters of each answer and reasoning
systemd-run --scope -q -p MemoryMax=2G -p MemorySwapMax=0 nice -n 15 env CUDA_VISIBLE_DEVICES="" \
  /usr/bin/python3 -I "$GATE/read_hard_tokens.py" "$OUT" > "$OUT/read_hard_tokens.txt" 2>&1
stamp "reader: $OUT/read_hard_tokens.txt (exit $?)"
# gpu_done (finish): arm stopped, prompt cache restored, live learned state checked, normal serving restored, lock released
