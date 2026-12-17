#!/bin/bash
# QDH harm gate (15 Dec): the first test of the idle exact pass (STRATA_HARM_IDLE, qdh-stage round 4).
#   Checks (owner's list):
#   (a) noise floor and mid-pass answers.  N1..N3 (STRATA_HARM_IDLE unset): C, wait 8 s, F; the three F answers are the
#       noise floor.  H1..H3 (STRATA_HARM_IDLE=1, STRATA_HARM_IDLE_WAIT=2): C, then F sent at C_end + WAIT + 0.5 s.  No
#       "pass started" line exists in the engine or the server (checked: the only pass lines are the end-of-pass line and
#       refusals), so the fallback the owner gave is used: WAIT + 0.5 s after C's last token, the pass has started (the
#       server polls every 0.5 s and needs WAIT s idle).  F must arrive mid-pass: the engine line must say abandoned yes.
#       Each H arm records F's time to first content token and the "harm pass:" line.
#   (b) latency: median F ttft (H) minus median F ttft (N), and the X ms of the abandoned passes (both in summary.txt).
#   (c) next turn reuses the K/V: R1 (the owner's "H2", renamed so it does not clash with the H arms): STRATA_HARM_IDLE=1,
#       WAIT=2.  C, then wait for the pass line that says abandoned no (the pass ran to the end), then F as the next turn of
#       the same conversation.  The engine's "prompt P tokens = R reused +" line gives R; R should be at least C's prompt.
#   Every arm: greedy (temperature 0), 35B on 8095 from the stage binary, with the server code of THIS tree
#   (Q4_SERVE=$STAGE for the arms only; finish unsets it before restore_serving, which keeps the default serving tree).
#   Per pass: positions checked and flips (the harm signal) are in each arm's engine.txt and in summary.txt.
#   Output: $QDH/gate/harm_gate/ : req/ (the fixed C and F requests), arm_<name>/ (C.json, F.json, engine.txt, status.txt),
#           answers/ (the C and F texts of every arm), summary.txt, summary.json, log.txt, DONE.
#   Live learned state: as row_gate.sh (learned_begin before the first start, the copies, the hash check in finish).
#   Downtime on 8095: 7 starts of the 35B (R1 and the six N/H arms, one start each; a start is up to ~15 min for the load) plus
#   about 2-5 min of requests per arm: about 1.5 h to 2 h in total.  The server is restored at the end by finish.
#   Env: none (the gate sets every engine env it needs; STRATA_HARM_IDLE* are unset in the shell first).
#        HARM_URL: the request target (default http://127.0.0.1:8095).  The PREFLIGHT points it at a fake server.
#   PREFLIGHT (15 Dec): before anything else, every harm_req.py command the arms run is run against harm_fake_server.py
#        in a scratch dir (no lock, no 8095, no GPU).  Any failing step refuses the run (no lock taken).
#        PREFLIGHT_ONLY=1 stops right after the preflight.
HERE=$(dirname "$(readlink -f "$0")")
. "$HERE/common.sh"
HREQ=$GATE/harm_req.py
HARM_URL=${HARM_URL:-http://127.0.0.1:8095}
export HARM_URL

unset Q4_SERVE STRATA_HARM_IDLE STRATA_HARM_IDLE_WAIT

# pf_step LABEL CMD...: runs one preflight step, shows its output, counts a failure (exit non-zero)
pf_step() {
  local label=$1 rc out
  shift
  out=$("$@" 2>&1); rc=$?
  [ -n "$out" ] && printf '%s\n' "$out" | sed 's/^/    | /'
  if [ "$rc" -eq 0 ]; then stamp "PREFLIGHT ok    $label"; else stamp "PREFLIGHT FAIL  $label (exit $rc)"; return 1; fi
}

# preflight: the arms' harm_req.py commands against the fake server.  Uses the locals of the function (FPID, SCR) through
# pf_fail, which stops the fake server by its exact PID.  Returns 0 only when every step passed.
preflight() {
  local SCR KF KEY PORT FPID="" A LOGF from c_end i SRC
  local HARM_URL
  local PY=/usr/bin/python3
  pf_fail() { [ -n "$FPID" ] && kill "$FPID" 2>/dev/null; [ -n "$FPID" ] && wait "$FPID" 2>/dev/null; stamp "PREFLIGHT REFUSED: scratch dir kept at $SCR"; return 1; }
  SCR=$(mktemp -d "${TMPDIR:-/tmp}/harm_preflight.XXXXXX") || { echo "PREFLIGHT: cannot make a scratch dir"; return 1; }
  stamp "PREFLIGHT: scratch dir $SCR (no lock, no server on 8095, no GPU)"
  KEY=$(python3 -I -c 'import secrets; print(secrets.token_urlsafe(24))') || return 1
  KF=$SCR/key.json
  python3 -I -c "import json,sys; json.dump({'api_key': sys.argv[1]}, open(sys.argv[2], 'w'))" "$KEY" "$KF" || return 1
  chmod 600 "$KF"
  HARM_FAKE_KEY=$KEY $PY -I "$GATE/harm_fake_server.py" --portfile "$SCR/port.txt" > "$SCR/fake_server.log" 2>&1 &
  FPID=$!
  i=0
  while [ ! -s "$SCR/port.txt" ] && kill -0 "$FPID" 2>/dev/null && [ "$i" -lt 50 ]; do sleep 0.2; i=$((i + 1)); done
  [ -s "$SCR/port.txt" ] || { stamp "PREFLIGHT FAIL  fake server did not start (see $SCR/fake_server.log)"; pf_fail; return 1; }
  PORT=$(cat "$SCR/port.txt")
  HARM_URL=http://127.0.0.1:$PORT
  export HARM_URL
  stamp "PREFLIGHT: fake server pid $FPID on $HARM_URL (stopped by this pid when the preflight ends)"

  pf_step "fake server refuses a request without the bearer key" test "$(curl -s -o /dev/null -w '%{http_code}' \
    -X POST "$HARM_URL/v1/chat/completions" -H 'Content-Type: application/json' -d '{}')" = 401 || { pf_fail; return 1; }

  SRC=$(ls "$STAGE"/docs/qdh-proposals/*.md | sort)
  pf_step "the notes sources exist" test -n "$SRC" || { pf_fail; return 1; }
  mkdir -p "$SCR/req"
  pf_step "build-c" $PY -I "$HREQ" build-c "$SCR/req/C.json" --chars 16000 --sources $SRC || { pf_fail; return 1; }
  cat > "$SCR/req/F_question.txt" <<'Q'
Without repeating the notes, say in two sentences what the idle harm pass measures, and what a flip would mean for the router.
Q

  # one arm (N1 shape): C send, field reads, sleep-until, next, F send, the engine-line copy, status, summary
  A=$SCR/arm_N1
  mkdir -p "$A"
  LOGF=$SCR/engine.log
  echo "preflight: no engine runs here; the lines after this one are written by the preflight itself (mock)" > "$LOGF"
  from=$(wc -l < "$LOGF")
  pf_step "arm N1: send C" $PY -I "$HREQ" send --key-file "$KF" --req "$SCR/req/C.json" --out "$A/C.json" || { pf_fail; return 1; }
  pf_step "arm N1: C http_status 200" test "$($PY -I "$HREQ" field "$A/C.json" http_status)" = 200 || { pf_fail; return 1; }
  pf_step "arm N1: C has a reply" test -n "$($PY -I "$HREQ" field "$A/C.json" text)" || { pf_fail; return 1; }
  pf_step "arm N1: C has no error" test -z "$($PY -I "$HREQ" field "$A/C.json" error)" || { pf_fail; return 1; }
  c_end=$($PY -I "$HREQ" field "$A/C.json" t_end)
  pf_step "arm N1: field t_end is a number" test -n "$c_end" || { pf_fail; return 1; }
  echo "strata serve: prompt 100 tokens = 0 reused + 100 read in 5 ms (20000.0 tok/s)" >> "$LOGF"
  pf_step "arm N1: sleep-until (8 s)" $PY -I "$HREQ" sleep-until "$c_end" 8 || { pf_fail; return 1; }
  pf_step "arm N1: next (F request)" $PY -I "$HREQ" next "$A/C.json" "$SCR/req/F_question.txt" "$A/F_req.json" || { pf_fail; return 1; }
  pf_step "arm N1: send F" $PY -I "$HREQ" send --key-file "$KF" --req "$A/F_req.json" --out "$A/F.json" || { pf_fail; return 1; }
  pf_step "arm N1: F http_status 200" test "$($PY -I "$HREQ" field "$A/F.json" http_status)" = 200 || { pf_fail; return 1; }
  pf_step "arm N1: F has a reply and a first-token time" test -n "$($PY -I "$HREQ" field "$A/F.json" ttft_content_s)" || { pf_fail; return 1; }
  echo "strata serve: harm pass: positions 4096, flips 0, 2150.3 ms, abandoned no, snapshot 123456 bytes, K/V 5000 -> 4200 tokens" >> "$LOGF"
  pf_step "wait-pass (want no)" $PY -I "$HREQ" wait-pass "$LOGF" "$from" 5 no || { pf_fail; return 1; }
  pf_step "wait-pass (want any)" $PY -I "$HREQ" wait-pass "$LOGF" "$from" 5 any || { pf_fail; return 1; }
  tail -n +$((from + 1)) "$LOGF" | grep -a -E 'strata serve: (harm pass|prompt [0-9]+ tokens)' > "$A/engine.txt"
  pf_step "arm N1: engine lines copied (2 expected)" test "$(wc -l < "$A/engine.txt")" -eq 2 || { pf_fail; return 1; }
  echo "ok" > "$A/status.txt"
  pf_step "summary (offline)" $PY -I "$HREQ" summary "$SCR" || { pf_fail; return 1; }
  pf_step "summary: N1 status ok" grep -q '^N1: status ok$' "$SCR/summary.txt" || { pf_fail; return 1; }
  pf_step "summary: F ttft is a number" grep -q 'F: ttft (first content) [0-9]' "$SCR/summary.txt" || { pf_fail; return 1; }
  pf_step "summary: answers written" test -s "$SCR/answers/N1_F.txt" || { pf_fail; return 1; }
  pf_step "selftest" $PY -I "$HREQ" selftest || { pf_fail; return 1; }

  kill "$FPID" 2>/dev/null
  wait "$FPID" 2>/dev/null
  stamp "PREFLIGHT: fake server pid $FPID stopped"
  FPID=""
  rm -rf "$SCR"
  stamp "PREFLIGHT: all steps passed (scratch dir removed)"
  return 0
}

# PREFLIGHT: before the lock, before the prechecks, before any server is touched
preflight || { echo "REFUSED: the preflight failed: no lock taken, 8095 untouched (see the FAIL lines above)"; exit 1; }
[ "${PREFLIGHT_ONLY:-0}" = 1 ] && { echo "PREFLIGHT_ONLY=1: stopping after the preflight (no lock, no output dir)"; exit 0; }

# prechecks, before the lock and before any server is touched (a refusal here leaves 8095 as it is)
[ -x "$BIN_STAGE/build-cuda/strata" ] || { echo "no stage binary at $BIN_STAGE/build-cuda/strata: run build_stage.sh first"; exit 1; }
grep -q 'harm pass: positions' "$BIN_STAGE/build-cuda/strata" || {
  echo "REFUSED: the stage binary has no 'harm pass: positions' line: it predates qdh-stage round 4 (3b127b3ca). Rebuild with build_stage.sh first."
  exit 1; }
grep -q '_harm_idle_loop' "$STAGE/serve/server.py" || { echo "REFUSED: $STAGE/serve/server.py has no _harm_idle_loop"; exit 1; }
/usr/bin/python3 -I "$HREQ" selftest > /dev/null || { echo "REFUSED: harm_req.py selftest failed"; exit 1; }

setup_out harm_gate
trap finish EXIT
cleanup_extra() { unset Q4_SERVE; }     # gpu_done: the stage tree is not used for the serving restore

# the fixed requests (CPU, before the lock): C (3-6K tokens of repo notes, greedy, 300 tokens) and F (greedy, 200 tokens), F
# built per arm from that arm's own C reply
mkdir -p "$OUT/req" "$OUT/answers"
SRC=$(ls "$STAGE"/docs/qdh-proposals/*.md | sort)
offline_py build_c /usr/bin/python3 -I "$HREQ" build-c "$OUT/req/C.json" --chars 16000 --sources $SRC \
  || { stamp "REFUSED: build-c did not run (no lock taken)"; exit 1; }
cat > "$OUT/req/F_question.txt" <<'Q'
Without repeating the notes, say in two sentences what the idle harm pass measures, and what a flip would mean for the router.
Q

# ---------------------------------------------------------------- GPU part (the 8095 lock)
take_lock
stop_server
learned_begin
# C's request file name is recorded in every C.json (send writes req_path), which "next" reads

# run_arm NAME MODE: one fresh server start (start35 clears the 35B prompt cache), then the arm's requests
#   MODE N: STRATA_HARM_IDLE unset; F 8 s after C.   MODE H: STRATA_HARM_IDLE=1 WAIT=2; F at C_end + 2.5 s (mid-pass).
#   MODE R: STRATA_HARM_IDLE=1 WAIT=2; F after the completed pass (abandoned no).
run_arm() {
  local name=$1 mode=$2 A="$OUT/arm_$1"
  mkdir -p "$A"
  if [ "$mode" = N ]; then
    envjson STRATA_LEARN_PROFILE=0 > "$T/q4_extra_env.json"
  else
    envjson STRATA_LEARN_PROFILE=0 STRATA_HARM_IDLE=1 STRATA_HARM_IDLE_WAIT=2 > "$T/q4_extra_env.json"
  fi
  export Q4_SERVE="$STAGE"
  start35 "$BIN_STAGE" "$name"
  unset Q4_SERVE
  if [ "$READY_OK" != 1 ]; then
    stamp "arm $name: not run (no ready server)"
    echo "NOT RUN" > "$A/status.txt"
    return 0
  fi
  local KF from c_end
  KF=$(key_file)
  from=$LOGN                                   # the engine log line count before this arm's server start
  stamp "arm $name ($mode): C"
  /usr/bin/python3 -I "$HREQ" send --key-file "$KF" --req "$OUT/req/C.json" --out "$A/C.json"
  c_end=$(/usr/bin/python3 -I "$HREQ" field "$A/C.json" t_end)
  case $mode in
    N) /usr/bin/python3 -I "$HREQ" sleep-until "$c_end" 8 ;;
    H) /usr/bin/python3 -I "$HREQ" sleep-until "$c_end" 2.5 ;;      # WAIT (2) + 0.5: the pass has started by then
    R) /usr/bin/python3 -I "$HREQ" wait-pass "$SERVER_LOG" "$from" 900 no > "$A/pass_before_F.txt" \
         || stamp "arm $name: the pass did not complete within 900 s (see pass_before_F.txt)" ;;
  esac
  /usr/bin/python3 -I "$HREQ" next "$A/C.json" "$OUT/req/F_question.txt" "$A/F_req.json"
  stamp "arm $name ($mode): F"
  /usr/bin/python3 -I "$HREQ" send --key-file "$KF" --req "$A/F_req.json" --out "$A/F.json"
  if [ "$mode" = H ]; then
    # the engine line for the abandoned pass comes after F's arrival: wait for it (from the arm's start)
    /usr/bin/python3 -I "$HREQ" wait-pass "$SERVER_LOG" "$from" 600 any > "$A/pass_line.txt" \
      || stamp "arm $name: no harm pass line within 600 s"
  fi
  # the arm's engine lines (the pass, the prompt lines) and the server's own harm lines (its stdout)
  tail -n +$((from + 1)) "$SERVER_LOG" | grep -a -E 'strata serve: (harm pass|prompt [0-9]+ tokens)' > "$A/engine.txt"
  grep -a 'harm pass' "$T/lan_server.out" >> "$A/engine.txt" 2>/dev/null
  stamp "arm $name: engine lines: $(wc -l < "$A/engine.txt"); $(grep -a -c 'harm pass: positions' "$A/engine.txt") harm pass line(s)"
  echo "ok" > "$A/status.txt"
  stop_server
}

run_arm N1 N
run_arm H1 H
run_arm N2 N
run_arm H2 H
run_arm N3 N
run_arm H3 H
run_arm R1 R

gpu_done        # serving restored, lock released: the summary is offline, beside the running server

# the summary (offline, no lock, offline_py)
offline_py harm_summary /usr/bin/python3 -I "$HREQ" summary "$OUT"
stamp "harm gate done: $OUT/summary.txt"
