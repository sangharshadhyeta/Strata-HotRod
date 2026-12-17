#!/bin/bash
# UNBOUNDED version of queue_hard5.sh (15 Dec), three arms in this order: off (host alone), f (spec f, fixed donor row 37 into
# host layer 0, weight 0.1), pool (spec v3 pool5: donor POOL, pick router, five fitted pairs, pool_ram_mib 512, weight 0.1; the
# pool arm is LAST so a pool problem does not block the other two).  Five hard questions: d081 d082 d083 d091 d133
# (unfinished at the 12,000-token cap in every arm of the first run: small/hard5_pool, all finish=length).  QUEUED: written,
# NOT started (chain2.sh starts it after the pool-only 12K-cap leg).
#
# What is unbounded here, and what is not:
#   max_tokens   200000 (the context is --max-context 262144: prompt + 200000 + 8 fits for these prompts; the server
#                rejects a larger max_tokens with 400 unless fit_max_tokens, serve/server.py:4975-4990).
#   thinking     no budget: the live config has answer_room false and reasoning_budget_tokens 0 (checked after each
#                start: $OUT/cfg_unbounded_<arm>.txt).  The per-request budget is 0 too (no reasoning_budget_tokens sent).
#   per question 10 MINUTES wall clock (USER, 15 Dec: binding).  At 110 tok/s that is about 66,000 tokens, far below
#                the 200000 cap, so the time limit is what ends a question that does not finish.
#   per arm      3 HOURS total.  Questions after the cap are recorded NOT RUN with the time spent.
#   client       streaming (stdlib client unbounded_ask.py, not research_run.py): reasoning_content and content are
#                written per chunk to res_<arm>_<id>.reasoning.txt / .content.txt, so a timeout keeps the thinking.
#                Socket timeout 4 hours (--timeout 14400); the 10-minute limit is a shutdown of the socket, then close.
#                Closing the connection makes the server cancel: serve/server.py (Strata-apichat, the tree 8095 runs)
#                sets cancel on the failed SSE write (serve/server.py:7309), the engine gets STOP (serve/server.py:1412).
#                The engine's "N generated in" line (lan_server.log) gives the exact count, recorded as engine_generated.
#   progress     every 60 s a line with the streamed characters, an estimate (chars/3.5, labelled est) and the engine's own
#                "thinking: N of max M" count (lan_server.out).
#
# Order: off, f, pool.  Questions one at a time per arm, in the order above.
# Output: /mnt/nvme/strata-data/qdh/gate/small/hard5_unbounded/ (refused when it exists: nothing is overwritten):
#   res_off.json, res_f.json, res_pool.json (the reader's input: {"questions": [...]}, rewritten after EACH question),
#   res_<arm>_<id>.reasoning.txt and .content.txt (streamed, flushed every 3 s),
#   pool_counters_by_question.txt (the engine's 'strata qdh pool' counters after each pool question),
#   cfg_unbounded_<arm>.txt, qdh_<arm>.txt, engine_<arm>.txt, thinking_<arm>.txt, probe/ (pool probe), POOL_STATUS.txt,
#   pool_counters.txt (the counters at the end of the pool arm), read_hard_tokens.txt, read_loops.txt, log.txt, DONE.
#
# Usage:  bash /root/.claude/jobs/743230e4/tmp/queue_hard5_unbounded.sh
#         (no env needed; MAXTOK / PER_Q_S / ARM_S may be set to override, defaults 200000 / 600 / 10800; BIN_POOL too)
# 8095: lock $T/8095.lock (take_lock) around the GPU part only; gpu_done restores normal serving at the end.
# 35B host: the Unsloth paths are exported for the generator and unset in the EXIT trap, as in queue_hard5.sh.
#
# Expected GPU time (worst case): 10 minutes per question and 5 questions per arm = 50 minutes per arm, so the 3-hour arm cap
# never binds; 3 arms = 2.5 hours at the most, plus three server starts, the pool probe (one token) and the restore.
# The real time is shorter when questions finish early; it is not known (the first run's thinking was > 12,000 tokens each).

HERE=/home/Projects/hotrod/Strata-donor-pool/tools/qdh/gate
QDH=/mnt/nvme/strata-data/qdh
SPEC_F=$QDH/row2/spec_f_fixed_w01.spec
SPEC_POOL=$QDH/row2/spec_pool5_w01.spec
BIN_POOL=${BIN_POOL:-/home/Projects/hotrod/Strata-donor-pool/build-cuda/strata}
POOL_TREE=$(dirname "$(dirname "$BIN_POOL")")      # start35 copies $Q4TREE/build-cuda/{strata,libstrata_kq.so}
IDS="d081 d082 d083 d091 d133"
MAXTOK=${MAXTOK:-200000}
PER_Q_S=${PER_Q_S:-600}
ARM_S=${ARM_S:-10800}
CLIENT_TIMEOUT=14400
OUTNAME=small/hard5_unbounded

# checks that touch nothing (before the lock, before any server is stopped)
if [ -e "$QDH/gate/$OUTNAME" ]; then
  echo "refused: $QDH/gate/$OUTNAME exists (nothing is overwritten; move it aside by hand first)"; exit 1
fi
[ -f "$HERE/common.sh" ] || { echo "refused: no common.sh at $HERE"; exit 1; }
[ -f "$HERE/unbounded_ask.py" ] || { echo "refused: no unbounded_ask.py at $HERE"; exit 1; }
[ -f "$SPEC_F" ] || { echo "refused: no row spec at $SPEC_F"; exit 1; }
# the pool arm runs only when its binary, spec and libstrata_kq.so are there; otherwise POOL SKIPPED (the other arms run)
POOL_READY=1
[ -f "$SPEC_POOL" ] || POOL_READY=0
[ -x "$BIN_POOL" ] || POOL_READY=0
[ -f "$POOL_TREE/build-cuda/libstrata_kq.so" ] || POOL_READY=0

. "$HERE/common.sh"
take_lock                     # exec 9> "$T/8095.lock"; flock 9   (the 8095 lock, held until gpu_done)
setup_out "$OUTNAME"
# 15 Dec: 8095's defaults now point at the RCO file; this test is the 35B Unsloth host
export Q4_GGUF=/home/Projects/models/qwen4-35b-a3b-unsloth-v31/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
export Q4_NAME=qwen4-35b-a3b-ud-q4_k_xl RT_PROFILE_DIR=/mnt/nvme/qwen4-pack/learned
trap 'unset Q4_GGUF Q4_NAME RT_PROFILE_DIR; finish' EXIT
cleanup_extra() { :; }

stamp "unbounded: max tokens $MAXTOK ; per question ${PER_Q_S} s ; per arm ${ARM_S} s ; client socket timeout $CLIENT_TIMEOUT s ; spec f: $SPEC_F ; pool binary: $BIN_POOL (ready: $POOL_READY) ; pool spec: $SPEC_POOL"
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

# the live config the server reads (lan_cfg.json, written by lan_server2.py at each start): no thinking budget, no answer
# room cut, the 262144 context.  A mismatch refuses the arm (not run, the server stopped).
unbounded_cfg_check() {   # unbounded_cfg_check ARM
  "$VENV_PY" -I - "$T/lan_cfg.json" "$MAXTOK" > "$OUT/cfg_unbounded_$1.txt" 2>&1 <<'EOF'
import json, sys
c = json.load(open(sys.argv[1]))
a = c.get("args", [])
ctx = a[a.index("--max-context") + 1] if "--max-context" in a else None
ok = c.get("answer_room") is False and int(c.get("reasoning_budget_tokens") or 0) == 0 and ctx == "262144"
print("answer_room:", c.get("answer_room"), " reasoning_budget_tokens:", c.get("reasoning_budget_tokens"),
      " max-context:", ctx, " reasoning_close_retry:", c.get("reasoning_close_retry"),
      " max_tokens cap:", sys.argv[2], " ->", "OK" if ok else "MISMATCH")
sys.exit(0 if ok else 1)
EOF
  local rc=$?
  cat "$OUT/cfg_unbounded_$1.txt"
  return $rc
}

pool_check() {   # pool_check TAG: POOL_OK=1 when the pool row opened since the start, 0 otherwise (refused or no line)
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

pool_capture() {   # the engine's pool counters (cumulative since open) for the pool arm, read after the server stops too
  tail -n +$((LOGN + 1)) "$SERVER_LOG" 2>/dev/null | grep -a 'strata qdh pool' > "$OUT/pool_counters.txt"
  stamp "pool counters: $OUT/pool_counters.txt ($(wc -l < "$OUT/pool_counters.txt") lines)"
}

for A in off f pool; do
  if [ "$A" = pool ] && [ "$POOL_READY" != 1 ]; then
    echo "POOL SKIPPED (no pool binary, spec or libstrata_kq.so: BIN_POOL=$BIN_POOL)" > "$OUT/POOL_STATUS.txt"
    stamp "POOL SKIPPED: $BIN_POOL is not ready; arm pool is not run (the other arms ran); continuing"
    continue
  fi
  case $A in
    f)    envjson STRATA_LEARN_PROFILE=0 STRATA_LA_LEARN=0 STRATA_QDH_ROW="$SPEC_F" > "$T/q4_extra_env.json" ;;
    pool) envjson STRATA_LEARN_PROFILE=0 STRATA_LA_LEARN=0 STRATA_QDH_ROW="$SPEC_POOL" > "$T/q4_extra_env.json" ;;
    *)    envjson STRATA_LEARN_PROFILE=0 STRATA_LA_LEARN=0 > "$T/q4_extra_env.json" ;;
  esac
  stamp "arm $A (unbounded)"
  if [ "$A" = pool ]; then TREE="$POOL_TREE"; else TREE="$BIN_STAGE"; fi
  start35 "$TREE" "$A"
  if [ "$READY_OK" = 1 ] && ! unbounded_cfg_check "$A"; then
    READY_OK=0
    stamp "arm $A not run: the live config is not the unbounded one (see cfg_unbounded_$A.txt)"
    stop_server
  fi
  if [ "$READY_OK" != 1 ]; then
    stamp "arm $A not run: the server did not start (every question recorded NOT RUN)"
    "$VENV_PY" -I "$HERE/unbounded_ask.py" --questions "$OUT/q.jsonl" --arm "$A" --out "$OUT/res_$A.json" \
      --engine-out "$T/lan_server.out" --engine-log "$SERVER_LOG" --not-run-reason "the server did not start"
    continue
  fi

  CNT_ARG=""
  if [ "$A" = pool ]; then
    # the pool row opens at the first request: a one-token probe first; no pool line (or a refusal) = POOL SKIPPED
    mkdir -p "$OUT/probe"
    printf '%s\n' '{"id": "probe", "q": 0, "prompt": "Reply with the single digit 7."}' > "$OUT/probe/q.jsonl"
    "$VENV_PY" -I "$HERE/unbounded_ask.py" --url http://127.0.0.1:8095 --api-key "$KEY" \
      --questions "$OUT/probe/q.jsonl" --arm pool_probe --out "$OUT/probe/res_pool_probe.json" \
      --max-tokens 1 --per-question-s 300 --arm-s 600 --timeout "$CLIENT_TIMEOUT" \
      --progress-s 60 --end-wait-s 120 --engine-out "$T/lan_server.out" --engine-log "$SERVER_LOG" > "$OUT/probe/probe.log" 2>&1
    stamp "probe request (pool arm) exit $?"
    pool_check pool_probe
    if [ "$POOL_OK" != 1 ]; then
      echo "POOL SKIPPED (refused or not open: see qdh_pool_probe.txt)" > "$OUT/POOL_STATUS.txt"
      stamp "POOL SKIPPED: the pool row was refused or did not open; arm pool is not run as an off arm; continuing"
      stop_server
      continue
    fi
    echo "POOL OPEN" > "$OUT/POOL_STATUS.txt"
    CNT_ARG="--counters-out $OUT/pool_counters_by_question.txt"
  fi

  "$VENV_PY" -I "$HERE/unbounded_ask.py" --url http://127.0.0.1:8095 --api-key "$KEY" \
    --questions "$OUT/q.jsonl" --arm "$A" --out "$OUT/res_$A.json" \
    --max-tokens "$MAXTOK" --per-question-s "$PER_Q_S" --arm-s "$ARM_S" --timeout "$CLIENT_TIMEOUT" \
    --progress-s 60 --end-wait-s 120 --engine-out "$T/lan_server.out" --engine-log "$SERVER_LOG" $CNT_ARG
  stamp "arm $A driver exit $?"
  tail -n +$((LOGN + 1)) "$SERVER_LOG" 2>/dev/null | grep -a -E "strata qdh|generated in" > "$OUT/engine_$A.txt"
  grep -a "thinking: " "$T/lan_server.out" > "$OUT/thinking_$A.txt" 2>/dev/null
  # switch check AFTER the requests: the row line is written at the first request
  if [ "$A" = off ]; then
    stamp "off arm: qdh lines in the engine log: $(grep -a -c 'strata qdh' "$OUT/engine_$A.txt")"
  elif [ "$A" = pool ]; then
    pool_check pool || true
  else
    switch_check "$A" || true
  fi
  stop_server
  if [ "$A" = pool ]; then pool_capture; fi
done

stamp "unbounded done"
# the readers (offline, no server): thinking/answer tokens, then the loop analysis of each reasoning text
systemd-run --scope -q -p MemoryMax=2G -p MemorySwapMax=0 nice -n 15 env CUDA_VISIBLE_DEVICES="" \
  /usr/bin/python3 -I "$GATE/read_hard_tokens.py" "$OUT" > "$OUT/read_hard_tokens.txt" 2>&1
stamp "reader: $OUT/read_hard_tokens.txt (exit $?)"
systemd-run --scope -q -p MemoryMax=2G -p MemorySwapMax=0 nice -n 15 env CUDA_VISIBLE_DEVICES="" \
  /usr/bin/python3 -I "$GATE/read_loops.py" "$OUT" > "$OUT/read_loops.txt" 2>&1
stamp "loop reader: $OUT/read_loops.txt (exit $?)"
# gpu_done (finish): arm stopped, prompt cache restored, live learned state checked, normal serving restored, lock released
