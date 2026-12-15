#!/bin/bash
# QDH gate, stage 1 recording and stage 2/4 fits.
#   Phase G  gen: the 35B on the SERVING binary and config, trace on (q4_gen.rtr2, prefill and every row), 60 prompts
#            (fit-dev/prompts.jsonl), max_tokens 3000; then QFN (first 30 prompts, max_tokens 1500, trace off: QFN's
#            decode text is not paired; its replay is).
#   Phase R  replay-build (target 100000 tokens, only the prompts BOTH models answered - record_pair.py takes that
#            intersection), then the replay through QFN and through the 35B, each with the router trace (prefill, every
#            row) and the learners off exactly as qdh_rec.sh sets them.  Prompt caches cleared before each.
#   Offline, 8095 STOPPED (memory check per job, offline_py): align.py pairs; align.py decode-vs-prompt (q4_gen vs
#            q4_replay); the fit (align.py --chunk 2048 --factor-rank 256 --top 8); expert_probe.py return-map on the best
#            2 pairs (--n 4); expert_probe.py --span on the best pair with --stride 4.
#   Then serving is restored (finish).
#
# RECORD_STAGES (env): all (default) runs G, R and the offline steps, output in gate/record/.
#   offline: G and R are skipped (their recordings exist in gate/record/); only O1-O5 run, with 8095 stopped, reading the
#            recordings from gate/record/ (q4_gen.rtr2, q4_replay.rtr2, qfn_replay.rtr2) and writing to gate/record_offline/.
#            Serving is still restored at the end (finish), as in every gate script.
#
# Roles: host = 35B (a: H 2048, 256 experts), donor = QFN (b: H 2560, 512 experts). Files: common.sh.
# LEARNED STATE (15 Dec): the test engine starts (G1, G2, R2, R3) use the copies made by learned_begin (common.sh); each
# start's config is checked for live paths; the live folders are hashed before and after (the verdict line).
# Downtime on 8095 (all): from the first start to the restore: five engine starts (35B gen, QFN gen, QFN replay, 35B replay,
# plus the restore), the generations (the 35B gen is the long part: up to 60 x 3000 tokens), and the offline steps (8095
# stopped). Expected: hours, mostly the 35B generation.
HERE=$(dirname "$(readlink -f "$0")")
. "$HERE/common.sh"
MODE=${RECORD_STAGES:-all}
case "$MODE" in all|offline) ;; *) echo "RECORD_STAGES must be all or offline (got '$MODE')"; exit 1 ;; esac
take_lock
if [ "$MODE" = offline ]; then setup_out record_offline; else setup_out record; fi
trap finish EXIT

RP=$STAGE/tools/qdh/record_pair.py
AL=$STAGE/tools/qdh/align.py
EP=$STAGE/tools/qdh/expert_probe.py
PROMPTS=$QDH/fit-dev/prompts.jsonl
URL=http://127.0.0.1:8095
TRACE_PF='"STRATA_ROUTER_TRACE_PREFILL":"1","STRATA_ROUTER_TRACE_PREFILL_EVERY":"1"'
REC=$QDH/gate/record               # the recordings (offline mode reads them here; "all" writes them to $OUT = this dir)
if [ "$MODE" = offline ]; then
  GEN_RTR=$REC/q4_gen.rtr2         # host (35B) gen trace
  A_RTR=$REC/q4_replay.rtr2        # host (35B) replay trace
  B_RTR=$REC/qfn_replay.rtr2       # donor (QFN) replay trace
else
  GEN_RTR=$OUT/q4_gen.rtr2
  A_RTR=$OUT/q4_replay.rtr2
  B_RTR=$OUT/qfn_replay.rtr2
fi
GA="$HOST_GGUF_DIR/*.gguf"
GB="$DONOR_GGUF_DIR/*.gguf"

cleanup_extra() { :; }
stop_server
learned_begin

if [ "$MODE" = all ]; then
# ---------------------------------------------------------------- Phase G
stamp "G1: gen on the 35B (serving binary, default config, trace on)"
envjson STRATA_LEARN_PROFILE=0 STRATA_ROUTER_TRACE_PREFILL=1 STRATA_ROUTER_TRACE_PREFILL_EVERY=1 \
  STRATA_ROUTER_TRACE="$GEN_RTR" > "$T/q4_extra_env.json"
start35 "" gen_q4
if [ "$READY_OK" = 1 ]; then
  stamp "gen q4 start"
  /usr/bin/python3 "$RP" gen --model-tag q4 --prompts "$PROMPTS" --out "$OUT/gen_q4.jsonl" --url "$URL" --key-file "$(key_file)" --max-tokens 3000 \
    > "$OUT/gen_q4.log" 2>&1
  stamp "gen q4 exit $?; $(wc -l < "$OUT/gen_q4.jsonl" 2>/dev/null) replies; trace $(ls -la "$GEN_RTR" 2>/dev/null | awk '{print $5}') bytes"
fi
stop_server

stamp "G2: gen on QFN (first 30 prompts, max_tokens 1500)"
envjson STRATA_LEARN_PROFILE=0 > "$T/q4_extra_env.json"
startqfn "" gen_qfn make_qfn_full_cfg.py
if [ "$READY_OK" = 1 ]; then
  /usr/bin/python3 "$RP" gen --model-tag qfn --prompts "$PROMPTS" --out "$OUT/gen_qfn.jsonl" --url "$URL" --key-file "$(key_file)" \
    --max-tokens 1500 --limit 30 > "$OUT/gen_qfn.log" 2>&1
  stamp "gen qfn exit $?; $(wc -l < "$OUT/gen_qfn.jsonl" 2>/dev/null) replies"
fi
stop_server

# ---------------------------------------------------------------- Phase R
stamp "R1: replay-build (target 100000 tokens)"
RF=()   # the repo text the replay is sliced from (each file one --repo-file)
for f in "$STAGE"/tools/qdh/*.py "$STAGE"/tools/quant_quality.py "$STAGE"/docs/qdh-proposals/*.md; do
  [ -f "$f" ] && RF+=(--repo-file "$f")
done
stamp "repo files for the replay: $(( ${#RF[@]} / 2 ))"
offline_py replay_build /usr/bin/python3 "$RP" replay-build --gen "$OUT/gen_q4.jsonl" --gen "$OUT/gen_qfn.jsonl" \
  --prompts "$PROMPTS" "${RF[@]}" --target-tokens 100000 --tokenizer-dir "$HOST_PACK/tokenizer" \
  --out "$OUT/replay.jsonl"
stamp "R1 done: $(wc -l < "$OUT/replay.jsonl" 2>/dev/null) conversations"

RENV="$(envjson STRATA_LEARN_PROFILE=0 STRATA_ROUTE_RESIDENT=0 STRATA_PREFILL_STANDIN=0 STRATA_MASK=0)"
stamp "R2: replay through QFN (trace: $B_RTR)"
python3 -I - "$RENV" "$TRACE_PF" "$B_RTR" > "$T/q4_extra_env.json" <<'PY'
import json, sys
env = json.loads(sys.argv[1])
env.update(json.loads("{" + sys.argv[2] + "}"))
env["STRATA_ROUTER_TRACE"] = sys.argv[3]
print(json.dumps(env))
PY
startqfn "" replay_qfn make_qfn_full_cfg.py
if [ "$READY_OK" = 1 ]; then
  /usr/bin/python3 "$RP" replay --replay "$OUT/replay.jsonl" --url "$URL" --key-file "$(key_file)" --out "$OUT/replay_log_qfn.txt" > "$OUT/replay_qfn.log" 2>&1
  stamp "replay qfn exit $?"
fi
stop_server

stamp "R3: replay through the 35B (trace: $A_RTR)"
python3 -I - "$RENV" "$TRACE_PF" "$A_RTR" > "$T/q4_extra_env.json" <<'PY'
import json, sys
env = json.loads(sys.argv[1])
env.update(json.loads("{" + sys.argv[2] + "}"))
env["STRATA_ROUTER_TRACE"] = sys.argv[3]
print(json.dumps(env))
PY
start35 "" replay_q4
if [ "$READY_OK" = 1 ]; then
  /usr/bin/python3 "$RP" replay --replay "$OUT/replay.jsonl" --url "$URL" --key-file "$(key_file)" --out "$OUT/replay_log_q4.txt" > "$OUT/replay_q4.log" 2>&1
  stamp "replay q4 exit $?"
fi
stop_server
else
  stamp "offline: G and R skipped; recordings from $REC"
  for f in "$GEN_RTR" "$A_RTR" "$B_RTR"; do
    [ -s "$f" ] || { stamp "no recording at $f: nothing to fit"; exit 1; }
  done
  stamp "recordings: $(ls -la "$GEN_RTR" "$A_RTR" "$B_RTR" | awk '{print $5, $9}' | tr '\n' ' ')"
fi

# ---------------------------------------------------------------- offline, 8095 stopped
stamp "O1: align pairs"
offline_py align_pairs "$VENV_PY" "$AL" pairs --a "$A_RTR" --b "$B_RTR" --a-gguf "$GA" --b-gguf "$GB" --out "$OUT/pairs.json"

stamp "O2: decode vs prompt (35B gen decode rows against its replay rows)"
offline_py decode_vs_prompt "$VENV_PY" "$AL" decode-vs-prompt --trace "$GEN_RTR" --replay "$A_RTR" \
  --gguf "$GA" --out "$OUT/decode_vs_prompt.json"

stamp "O3: fit (--chunk 2048 --factor-rank 256 --top 8)"
# the prompt-group split sidecar: replay-build writes replay.kinds.jsonl beside replay.jsonl (in "all" mode that is
# $OUT = $REC; in offline mode it is the recording dir $REC, the same file)
KINDS_ARG=()
if [ -s "$REC/replay.kinds.jsonl" ]; then
  KINDS_ARG=(--kinds "$REC/replay.kinds.jsonl")
  stamp "O3: kinds sidecar $REC/replay.kinds.jsonl"
else
  stamp "O3: no kinds sidecar at $REC/replay.kinds.jsonl: fit runs without the prompt-group split (align.py warns)"
fi
offline_py fit "$VENV_PY" "$AL" --a "$A_RTR" --b "$B_RTR" --out "$OUT/fit" --chunk 2048 --factor-rank 256 --top 8 "${KINDS_ARG[@]}"

if [ -f "$OUT/fit/report.json" ]; then
  stamp "O4: expert_probe return-map on the best 2 pairs (--n 4)"
  offline_py return_map /usr/bin/python3 "$EP" return-map --report "$OUT/fit/report.json" --a-rtr2 "$A_RTR" \
    --a-gguf "$GA" --b-rtr2 "$B_RTR" --b-gguf "$GB" --pairs 2 --n 4 --out "$OUT/return_map"

  stamp "O5: expert_probe --span on the best pair (--stride 4)"
  offline_py span /usr/bin/python3 "$EP" --report "$OUT/fit/report.json" --a-rtr2 "$A_RTR" \
    --a-gguf "$GA" --b-rtr2 "$B_RTR" --b-gguf "$GB" --pairs 1 --span --stride 4 --out "$OUT/span"
else
  stamp "O4/O5 skipped: no fit report"
fi
stamp "record done (mode $MODE)"
