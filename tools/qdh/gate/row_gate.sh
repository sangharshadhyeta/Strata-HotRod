#!/bin/bash
# QDH gate, stage 3: the row tests on the stage binary (QDH_STAGE_BIN = $BIN_STAGE, built by build_stage.sh).
# LOCK (15 Dec): the 8095 lock is held ONLY for the GPU part: the quant runs, the reference and small-weight server arms,
# the exchanged-roles arms.  Everything else is offline and runs after gpu_done, without the lock, beside the server:
# specs and the research slice (before the lock), quant compare and bitcheck, the row_ref checks of the dumps, speed_summary.
#   (i)   raw scores, in an EXACT regime (14 Dec): tools/quant_quality.py run (teacher-forced STRATA_LOGPOS, starts its own
#         engine) with the 35B serving config (make_qwen4_cfg.py + q4_variant_mtp.json), with every learner, stand-in,
#         mask, tuner and PCIe-share switch that changes the answer from run to run turned off (EXACT_ENV below, each
#         name checked in the source; the list is in the gate's report).  Arms: unset, unset again (the noise floor, must
#         now be bit-identical), spec (a) at weight 0 (must be bit-identical to unset), spec (c) at weight 1 (router),
#         spec (f) at weight 0.1 (fixed).  Then `compare` against the first unset run, and tsv_bitcheck.py reports, for
#         unset2 and spec_a against unset1, the positions whose logp(target) differs at all and the max abs difference.
#         The derived config changes only: exe and lib_dirs (the stage binary), --expert-profile-save is dropped (a
#         learned file is never written by a test), and the env block gets EXACT_ENV.  quant_quality's own fixed flags
#         (--expert-cache 1, --kv fp16, --max-context seg+512, no prompt cache) stay; they are the tool's design.
#   (ii)  weight 1 = reference: 35B on the server with spec (b) and spec (c), STRATA_QDH_ROW_DUMP; one prompt with a
#         32-token answer (prompt path and decode path in one request); then row_ref.py check on <dump> and <dump>.decode
#         (the dumps are written between windows).  The checks run with 8095 stopped (the offline memory rule).
#   (iii) small-weight answers and speed: spec (d) (router, weight 0.1) and spec (f) (fixed, weight 0.1), one server start
#         each, on the server; research_run on the slice of data/qdh_panel/panel.jsonl named by IDS (16 ids, comma list,
#         required); speed_summary.py after each stop.
#   (iv)  exchanged roles: QFN as host (start_8095_qfn.sh with QFN_TREE = the stage binary dir, make_qfn_cfg.py) with
#         spec (e0) at weight 0, then spec (e1) at weight 1 with its dump; one prompt; row_ref check; the engine's qdh lines.
# Donor / host files: see common.sh.  Donor profile for (c)/(d): $DONOR_PROFILE; for (e): $HOST_PROFILE (the 35B's
# learned profile, read only, STRATA_LEARN_PROFILE=0).
# LEARNED STATE (15 Dec): every test engine start, and the quant_quality engine, uses the copies made by learned_begin
# (common.sh): the 35B's config is the gate's variant35.json, the QFN config goes through qfn_gate_cfg.py; each start's
# config is checked for live paths before and after the start.  The live folders are hashed before and after (finish).
# Env: IDS (required for (iii)), MAXTOK (research_run --max-tokens, default 2000).
# Downtime on 8095: from the stop at the start to the restore at the end (~4 starts of the 35B, 2 of QFN, plus the
# quant_quality engine starts; each 35B start is up to ~15 min for the load). Output: /mnt/nvme/strata-data/qdh/gate/row_gate/.
HERE=$(dirname "$(readlink -f "$0")")
. "$HERE/common.sh"
[ -x "$BIN_STAGE/build-cuda/strata" ] || { echo "no stage binary at $BIN_STAGE/build-cuda/strata: run build_stage.sh first"; exit 1; }
: "${IDS:?IDS (16 panel ids, comma list) is required for (iii)}"
QT=$STAGE/tools/quant_quality.py
SP=$ROW2
PY=$VENV_PY
setup_out row_gate
trap finish EXIT
cleanup_extra() { :; }
mkdir -p "$OUT/quant" "$OUT/ref" "$OUT/exch" "$OUT/small"

# ---------------------------------------------------------------- offline before the lock (CPU only, the server keeps serving)
cat > "$OUT/prompt.txt" <<'PROMPT'
A mixture-of-experts layer sends each token to a small number of experts chosen by a learned router. The point of
the design is that only a few expert networks run per token, so the model can hold many more parameters than it spends
compute on. The price is that the router must spread the load: when it collapses onto a few experts, those experts
become a bottleneck, the rest learn nothing, and quality drops in ways that are hard to see from the average loss.
Explain, in plain language and in your own words, why the router needs a balancing signal during training, what the
signal looks like, and what goes wrong when it is too weak or too strong. Then list five practical checks that a
person could run on a training log to detect router collapse early, and explain each one in two sentences. Finish with
a short paragraph on how the same trade-off between load balance and specialisation shows up at inference time, when
the experts are read from slow storage and only some of them fit in fast memory.
PROMPT
PROMPT
# ---------------------------------------------------------------- specs
offline_py specs "$PY" -I "$STAGE/tools/qdh/gate/row_specs.py" | tail -n 3

python3 -I - "$IDS" "$STAGE/data/qdh_panel/panel.jsonl" "$OUT/small/slice.jsonl" <<'PY'
import json, sys
want = [s for s in sys.argv[1].split(",") if s]
rows = {}
for line in open(sys.argv[2], encoding="utf-8"):
    if line.strip():
        r = json.loads(line)
        rows[r["id"]] = r
missing = [i for i in want if i not in rows]
if missing:
    raise SystemExit("ids not in the panel: %s" % missing)
with open(sys.argv[3], "w", encoding="utf-8") as f:
    for i in want:
        f.write(json.dumps(rows[i]) + "\n")
print("slice:", len(want), "items")
PY
PY
stamp "(iii) slice written: $OUT/small/slice.jsonl"

# The exact regime for the quant arms (i).  Each name was grepped in the source (14 Dec); the value turns the switch off:
#   STRATA_ROUTE_RESIDENT=0   stand-ins off: prefill.cpp:3391 and verify.cpp route_resident_cfg (margin <= 0 is off, verify.cpp:441)
#   STRATA_MASK=0             the mask off: generate.cpp:5776-5780 (share = atof, share > 0 needed); mask_env (verify.cpp:11541)
#   STRATA_LA_LEARN=0         the look-ahead learner off: verify.cpp:151 (mode 0), generate.cpp:9226
#   STRATA_LOOKAHEAD=0        the look-ahead off altogether: generate.cpp:8578 (its tail reads and their "drive busy" timing)
#   STRATA_STANDIN_LEARN=0    the stand-in learner off: verify.cpp:2687-2690
#   STRATA_STANDIN_BALANCE=0  verify.cpp:2695
#   STRATA_SUBFIT_APPLY=off   the sub-fit correction off: verify.cpp:2595 (subfit_apply_env_on); its learner follows it (verify.cpp:2600)
#   STRATA_PCIE_BALANCE=0     the PCIe balance off: generate.cpp:4716-4718
#   STRATA_ONLINE_TUNE=0      the online tuner off (it times decode windows and changes settings): generate.cpp:12262-12263
#   STRATA_LAYER_LIVE=0       the layer-live thresholds off; they are also kept across restarts in layer-live.bin, which the
#                             second run would otherwise read (generate.cpp:12165, live_start at 12167; expert_source.cpp:6199)
#   STRATA_TAIL_WEIGHT=0      no flat tail-weight skip: generate.cpp:12154 (a named value, so the default 0.02 is not set);
#                             expert_source.cpp:6163 (0 = off).  quant_quality already sets STRATA_ROUTE_TAIL_SKIP=0.
#   STRATA_LEARN_PROFILE=0    no profile save (generate.cpp:4000, 4583); already in the serving config's env.
#   STRATA_OWN_SAVE=0         no own-mode save (loop_adapter.cu:1689); already in the serving config's env.
# Left on, and why: MTP drafter and STRATA_SPEC_PROB (the drafts follow the generated token; the scored positions are read,
# not drafted - checked by reading only), --kv-grow (buffer growth, same values), the SM86 defaults (deterministic kernels).
# The unset/unset2 bit-identity test (tsv_bitcheck) is what shows whether this list is complete.
EXACT_ENV='{"STRATA_ROUTE_RESIDENT":"0","STRATA_MASK":"0","STRATA_LA_LEARN":"0","STRATA_LOOKAHEAD":"0","STRATA_STANDIN_LEARN":"0","STRATA_STANDIN_BALANCE":"0","STRATA_SUBFIT_APPLY":"off","STRATA_PCIE_BALANCE":"0","STRATA_ONLINE_TUNE":"0","STRATA_LAYER_LIVE":"0","STRATA_TAIL_WEIGHT":"0","STRATA_LEARN_PROFILE":"0","STRATA_OWN_SAVE":"0"}'

# ---------------------------------------------------------------- GPU part (the 8095 lock)
take_lock
stop_server
learned_begin

# ---------------------------------------------------------------- (i) raw scores
stamp "(i) raw scores"
envjson STRATA_LEARN_PROFILE=0 > "$T/q4_extra_env.json"
# the 35B config with the copies (the gate's variant file and pack farm), then the derived quant config from it
( cd "$T" && Q4_VARIANT="$OUT/variant35.json" Q4_PACK="$OUT/pack_host" python3 -I make_qwen4_cfg.py > "$OUT/cfg_quant_base.txt" 2>&1 )
python3 -I - "$T/qwen4_cfg.json" "$BIN_STAGE/build-cuda" "$EXACT_ENV" "$OUT/cache_quant" > "$OUT/quant/qwen4_gate_cfg.json" <<'PY'
import json, sys
c = json.load(open(sys.argv[1]))
stage = sys.argv[2]
c["exe"] = stage + "/strata"
c["lib_dirs"] = [stage]
c.setdefault("env", {}).update(json.loads(sys.argv[3]))   # the exact regime (EXACT_ENV): overrides the serving env
c["prompt_cache_path"] = sys.argv[4]                    # the gate's own (empty) cache, not the served one
a = c["args"]
while "--expert-profile-save" in a:
    i = a.index("--expert-profile-save")
    del a[i:i + 2]          # a test never writes the learned profile (the copy's save path is dropped here too)
c["args"] = a
json.dump(c, sys.stdout, indent=1)
PY
check35_file "$OUT/quant/qwen4_gate_cfg.json" quant-derived || { stamp "REFUSED: the quant config names a live path"; exit 1; }
stamp "derived quant config: $OUT/quant/qwen4_gate_cfg.json"
run_q() {   # run_q NAME [--env K=V]: one quant_quality run (its own engine, the cache cleared first)
  local name=$1; shift
  clear_dir "$OUT/cache_quant"
  stamp "quant run $name $*"
  /usr/bin/python3 "$QT" run --config "$OUT/quant/qwen4_gate_cfg.json" --out "$OUT/quant/$name.tsv" \
    --ids "$STAGE/data/quant_quality/v1/set.ids.json" --min-free-gb 16 "$@" > "$OUT/quant/$name.log" 2>&1
  stamp "quant run $name exit $?"
  grep -a 'strata qdh' "$OUT/quant/$name.tsv.stderr.txt" > "$OUT/quant/$name.qdh.txt" 2>/dev/null
  stamp "  qdh lines: $(wc -l < "$OUT/quant/$name.qdh.txt" 2>/dev/null)"
}
run_q unset1
run_q unset2
run_q spec_a --env "STRATA_QDH_ROW=$SP/spec_a_fixed_w0.spec"
run_q spec_c --env "STRATA_QDH_ROW=$SP/spec_c_router_w1.spec"
run_q spec_f --env "STRATA_QDH_ROW=$SP/spec_f_fixed_w01.spec"

# ---------------------------------------------------------------- ask: one request, 32 tokens (prompt and decode paths)
ask() {   # ask OUTFILE: the fixed prompt, 32 new tokens, greedy, on 8095
  python3 -I - "$OUT/prompt.txt" 32 > "$1.req.json" <<'PY'
import json, sys
print(json.dumps({"model": "x", "temperature": 0, "max_tokens": int(sys.argv[2]), "stream": False,
                  "messages": [{"role": "user", "content": open(sys.argv[1], encoding="utf-8").read()}]}))
PY
  curl -s -m 1800 localhost:8095/v1/chat/completions -H 'Content-Type: application/json' \
    -H "Authorization: Bearer $KEY" --data-binary @"$1.req.json" > "$1"
  stamp "answer: $(head -c 240 "$1" | tr '\n' ' ')"
}
# ---------------------------------------------------------------- (ii) reference, weight 1 (dumps; checked after gpu_done)
for arm in b c; do
  case $arm in b) SPEC=spec_b_fixed_w1.spec ;; c) SPEC=spec_c_router_w1.spec ;; esac
  stamp "(ii) reference arm $arm ($SPEC)"
  envjson STRATA_LEARN_PROFILE=0 STRATA_QDH_ROW="$SP/$SPEC" STRATA_QDH_ROW_DUMP="$OUT/ref/dump_$arm" > "$T/q4_extra_env.json"
  start35 "$BIN_STAGE" "ref_$arm"
  if [ "$READY_OK" = 1 ]; then
    ask "$OUT/ref/answer_$arm.json"
    switch_check "ref_$arm"
  fi
  stop_server
done

# ---------------------------------------------------------------- (iii) small weight: answers (speed after gpu_done)
stamp "(iii) spec (d) and spec (f) on the server, research_run on the slice"
for arm in d f; do
  case $arm in d) SPEC=spec_d_router_w01.spec ;; f) SPEC=spec_f_fixed_w01.spec ;; esac
  envjson STRATA_LEARN_PROFILE=0 STRATA_QDH_ROW="$SP/$SPEC" > "$T/q4_extra_env.json"
  start35 "$BIN_STAGE" "small_$arm"
  if [ "$READY_OK" = 1 ]; then
    "$VENV_PY" -I "$STAGE/tools/research_run.py" --url http://127.0.0.1:8095 --api-key "$KEY" \
      --questions "$OUT/small/slice.jsonl" --max-tokens "${MAXTOK:-2000}" --split all \
      --json "$OUT/small/results_$arm.json" > "$OUT/small/research_$arm.log" 2>&1
    stamp "research_run ($arm) exit $?"
    switch_check "small_$arm"
  fi
  stop_server
done

# ---------------------------------------------------------------- (iv) exchanged roles: QFN as host (dumps; checked after gpu_done)
stamp "(iv) exchanged roles: QFN host, 35B donor"
for w in 0 1; do
  if [ "$w" = 0 ]; then
    envjson STRATA_LEARN_PROFILE=0 STRATA_QDH_ROW="$SP/spec_e0_exch_router_w0.spec" > "$T/q4_extra_env.json"
  else
    envjson STRATA_LEARN_PROFILE=0 STRATA_QDH_ROW="$SP/spec_e1_exch_router_w1.spec" \
      STRATA_QDH_ROW_DUMP="$OUT/exch/dump_w1" > "$T/q4_extra_env.json"
  fi
  startqfn "$BIN_STAGE" "exch_w$w" make_qfn_cfg.py
  if [ "$READY_OK" = 1 ]; then
    ask "$OUT/exch/answer_w$w.json"
    switch_check "exch_w$w"
  fi
  stop_server
done

gpu_done        # serving restored, the lock released: the analysis below runs beside the server

# ---------------------------------------------------------------- offline analysis (no lock)
offline_py quant_compare /usr/bin/python3 "$QT" compare "$OUT/quant/unset1.tsv" "$OUT/quant/unset2.tsv" \
  "$OUT/quant/spec_a.tsv" "$OUT/quant/spec_c.tsv" "$OUT/quant/spec_f.tsv" --segments --json "$OUT/quant/compare.json"
# bit identity: unset2 and spec_a against unset1 (the file's own report: $OUT/quant/bitcheck.json)
offline_py quant_bitcheck /usr/bin/python3 "$STAGE/tools/qdh/gate/tsv_bitcheck.py" "$OUT/quant/bitcheck.json" \
  "$OUT/quant/unset1.tsv" "$OUT/quant/unset2.tsv" "$OUT/quant/unset1.tsv" "$OUT/quant/spec_a.tsv"

# row_ref checks of the dumps (prompt path and decode path)
offline_py check_prompt_b "$PY" -I "$STAGE/tools/qdh/row_ref.py" check --dump "$OUT/ref/dump_b" --spec "$SP/spec_b_fixed_w1.spec"
offline_py check_decode_b "$PY" -I "$STAGE/tools/qdh/row_ref.py" check --dump "$OUT/ref/dump_b.decode" --spec "$SP/spec_b_fixed_w1.spec"
offline_py check_prompt_c "$PY" -I "$STAGE/tools/qdh/row_ref.py" check --dump "$OUT/ref/dump_c" --spec "$SP/spec_c_router_w1.spec"
offline_py check_decode_c "$PY" -I "$STAGE/tools/qdh/row_ref.py" check --dump "$OUT/ref/dump_c.decode" --spec "$SP/spec_c_router_w1.spec"
offline_py check_prompt_exch "$PY" -I "$STAGE/tools/qdh/row_ref.py" check --dump "$OUT/exch/dump_w1" --spec "$SP/spec_e1_exch_router_w1.spec"
offline_py check_decode_exch "$PY" -I "$STAGE/tools/qdh/row_ref.py" check --dump "$OUT/exch/dump_w1.decode" --spec "$SP/spec_e1_exch_router_w1.spec"

# speed of the small-weight answers
for arm in d f; do
  [ -f "$OUT/small/results_$arm.json" ] && python3 -I "$STAGE/tools/qdh/gate/speed_summary.py" "$OUT/small/results_$arm.json"
done

stamp "row gate done"
