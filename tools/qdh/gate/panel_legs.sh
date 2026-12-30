#!/bin/bash
# QDH gate, stage 6: one leg of the three-leg panel (tools/research_run.py on data/qdh_panel/panel.jsonl, all 144
# items, max_tokens 6000, split all). Usage: LEG=host|donor|hybrid [SPEC=<spec file>] panel_legs.sh
#   host   : the 35B on the DEFAULT serving binary and config (Q4TREE unset), extra env {"STRATA_LEARN_PROFILE":"0"}.
#   donor  : QFN served by start_8095_qfn.sh with make_qfn_full_cfg.py (QFN's served config, as the earlier donor-alone runs)
#            and the default binary, STRATA_LEARN_PROFILE 0.
#   hybrid : the 35B on the STAGE binary ($BIN_STAGE), with STRATA_QDH_ROW=$SPEC (required), STRATA_LEARN_PROFILE 0.
# Results: /mnt/nvme/strata-data/qdh/panel/results-<leg>.json (research_run --json). Output dir: gate/panel_legs/<leg>/.
# LEARNED STATE (15 Dec): the test starts use copies of the live learned folders (learned_begin, common.sh); the live
# folders are hashed before and after (live_hashes_*.txt, the verdict line at the end).
# Lock: the GPU part only (start to the end of the research run); gpu_done restores serving and releases the lock.
# Downtime on 8095: one engine start (up to ~15 min for the 35B load) plus the
# panel run (144 items, up to 6000 tokens each: hours on the 35B, longer on QFN at ~20 tok/s).
HERE=$(dirname "$(readlink -f "$0")")
. "$HERE/common.sh"
: "${LEG:?LEG=host|donor|hybrid}"
take_lock
setup_out "panel_legs/$LEG"
trap finish EXIT
cleanup_extra() { :; }
mkdir -p "$QDH/panel"
stop_server
learned_begin

case "$LEG" in
  host)
    stamp "leg host: 35B, default serving binary and config"
    envjson STRATA_LEARN_PROFILE=0 > "$T/q4_extra_env.json"
    start35 "" host
    ;;
  donor)
    stamp "leg donor: QFN, served config (make_qfn_full_cfg.py) and default binary"
    envjson STRATA_LEARN_PROFILE=0 > "$T/q4_extra_env.json"
    startqfn "" donor make_qfn_full_cfg.py
    ;;
  hybrid)
    : "${SPEC:?SPEC=<spec file> is required for the hybrid leg}"
    [ -x "$BIN_STAGE/build-cuda/strata" ] || { stamp "no stage binary: run build_stage.sh first"; exit 1; }
    stamp "leg hybrid: 35B on the stage binary, spec $SPEC"
    envjson STRATA_LEARN_PROFILE=0 STRATA_QDH_ROW="$SPEC" > "$T/q4_extra_env.json"
    start35 "$BIN_STAGE" hybrid
    ;;
  *) stamp "unknown LEG '$LEG'"; exit 1 ;;
esac

if [ "$READY_OK" = 1 ]; then
  if [ "$LEG" = hybrid ]; then switch_check hybrid; fi
  "$VENV_PY" -I "$STAGE/tools/research_run.py" --url http://127.0.0.1:8095 --api-key "$KEY" \
    --questions "$STAGE/data/qdh_panel/panel.jsonl" --max-tokens 6000 --split all \
    --json "$QDH/panel/results-$LEG.json" > "$OUT/research_$LEG.log" 2>&1
  stamp "research_run exit $? ; results $QDH/panel/results-$LEG.json"
else
  stamp "leg $LEG not run: the server did not start"
fi
gpu_done                      # serving restored, lock released (no offline analysis in this script)
stamp "panel leg $LEG done"
