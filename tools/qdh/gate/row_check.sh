#!/bin/bash
# QDH gate, row check: tools/qdh/row_ref.py check on the engine dumps that the last row gate run (row_gate.sh) wrote.
# Offline only (CPU): NO 8095 lock, the server is never stopped or restored.  No GPU, no engine start.
# LEARNED STATE (15 Dec): no engine starts here and no learned file is read or written by row_ref.py check (the specs' donor
# profile, if a spec names one, is only read by the engine, not by this check), so no learned check is made.
#
#   ref/dump_b  (+ .decode)  with spec_b_fixed_w1.spec     (fixed, weight 1)
#   ref/dump_c  (+ .decode)  with spec_c_router_w1.spec    (router, weight 1)
#   exch/dump_w1 (+ .decode) with spec_e1_exch_router_w1.spec  (exchanged roles: QFN as host, router, weight 1)
#
# Each check writes its output to $OUT/<step>.txt and to the log ($OUT/log.txt).  row_ref.py check is run with the venv
# python (offline_py: memory gate, capped by systemd-run).  Output dir: $QDH/gate/row_check/.

HERE=$(dirname "$(readlink -f "$0")")
. "$HERE/common.sh"

ROW_GATE=$QDH/gate/row_gate
SPECS=$QDH/row2
ROW_CHECK=$STAGE/tools/qdh/row_ref.py

# ---------------------------------------------------------------- functions (all defined before the trap can fire)
step() {   # step NAME DUMP SPEC: one offline check; its output to $OUT/NAME.txt and the log
  local name=$1 dump=$2 spec=$3 rc
  offline_py "$name" "$VENV_PY" -I "$ROW_CHECK" check --dump "$dump" --spec "$spec" 2>&1 | tee -a "$OUT/$name.txt"
  rc=${PIPESTATUS[0]}
  stamp "step $name exit $rc (output $OUT/$name.txt)"
  return "$rc"
}

# ---------------------------------------------------------------- output (no lock, no server change)
setup_out row_check
trap finish EXIT

# ---------------------------------------------------------------- inputs must exist
for f in "$ROW_CHECK" "$ROW_GATE/ref/dump_b" "$ROW_GATE/ref/dump_b.decode" "$ROW_GATE/ref/dump_c" "$ROW_GATE/ref/dump_c.decode" \
         "$ROW_GATE/exch/dump_w1" "$ROW_GATE/exch/dump_w1.decode" "$SPECS/spec_b_fixed_w1.spec" "$SPECS/spec_c_router_w1.spec" \
         "$SPECS/spec_e1_exch_router_w1.spec"; do
  [ -f "$f" ] || { stamp "missing input: $f"; exit 1; }
done
stamp "inputs ok: $ROW_CHECK, dumps under $ROW_GATE, specs under $SPECS"

# ---------------------------------------------------------------- the checks
step ref_b_prompt  "$ROW_GATE/ref/dump_b"          "$SPECS/spec_b_fixed_w1.spec"
step ref_b_decode  "$ROW_GATE/ref/dump_b.decode"   "$SPECS/spec_b_fixed_w1.spec"
step ref_c_prompt  "$ROW_GATE/ref/dump_c"          "$SPECS/spec_c_router_w1.spec"
step ref_c_decode  "$ROW_GATE/ref/dump_c.decode"   "$SPECS/spec_c_router_w1.spec"
step exch_prompt   "$ROW_GATE/exch/dump_w1"        "$SPECS/spec_e1_exch_router_w1.spec"
step exch_decode   "$ROW_GATE/exch/dump_w1.decode" "$SPECS/spec_e1_exch_router_w1.spec"

stamp "row check done"
# finish (trap): DONE is written; the server was not touched
