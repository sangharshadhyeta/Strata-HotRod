#!/bin/bash
# Qwen4 loop check (WRITTEN, NOT RUN). Modelled on gate_check2.sh: takes the 8095 lock, builds, runs the server per arm, restores serving.
#   Arm A: main (a05d7817e, the q4-loop branch before the loop changes), loop off   -> reference
#   Arm B: q4-loop (this branch), loop off                                           -> must be byte-identical to A
#   Arm C: q4-loop, loop on: --loop-adapter own --loop-passes 2 (no file exists for Qwen4)  -> speed, and the answers read by hand
# Same server settings in every arm (the serving variant file as it is now, RCO build by default); temperature 0; four short prompts.
# The prompt cache (saved to disk across restarts) is moved aside for each arm so an arm never answers from another arm's cache.
# Estimated time: 2 to 3 hours (two engine builds, three server starts, the prompts); not measured.
T=/root/.claude/jobs/743230e4/tmp
O=/mnt/nvme/strata-data/qdh/q4_loop_check; D=$O/logs
L=/home/Projects/hotrod/Strata-q4-loop
REF=/home/Projects/hotrod/Strata-q4-loop-main
PC=/mnt/nvme/qwen4-rco-pack/prompt-cache
mkdir -p $O $D
: > $O/progress.txt
log() { echo "$(date +%H:%M:%S) $*" >> $O/progress.txt; }

exec 9> $T/8095.lock; flock 9
log "lock taken"

# keep the serving state to put back at the end
cp -f $T/q4_variant.json $O/q4_variant.before.json 2>/dev/null || echo '{}' > $O/q4_variant.before.json
cp -f $T/q4_extra_env.json $O/q4_extra_env.before.json 2>/dev/null || echo '{}' > $O/q4_extra_env.before.json
[ -d $PC ] && mv $PC $O/prompt-cache.before-check
mkdir -p $PC

restore() {
  bash $T/stop_8095.sh > /dev/null 2>&1
  cp -f $O/q4_variant.before.json $T/q4_variant.json
  cp -f $O/q4_extra_env.before.json $T/q4_extra_env.json
  rm -rf $PC; [ -d $O/prompt-cache.before-check ] && mv $O/prompt-cache.before-check $PC
  Q4_NOFLAG=1 bash $T/start_8095_q4model.sh > $O/gate_restore.txt 2>&1
  log "8095 restored: $(head -1 $O/gate_restore.txt | cut -c1-40)"
  flock -u 9
  touch $O/DONE
}

# reference tree: main at a05d7817e as a detached worktree (the first run creates it)
if [ ! -d $REF ]; then
  git -C $L worktree add --detach $REF a05d7817e >> $O/progress.txt 2>&1 || { log "worktree for main failed"; restore; exit 1; }
fi

# build both trees (build_tree.sh stops the server first; the lock is held)
STRATA_TREE=$REF bash $T/build_tree.sh q4loop_ref > /dev/null 2>&1
grep -q "build exit 0" $T/build_tree_q4loop_ref.txt || { log "BUILD FAILED: main"; cut -c1-200 $T/build_tree_q4loop_ref.txt | tail -20 >> $O/progress.txt; restore; exit 1; }
STRATA_TREE=$L bash $T/build_tree.sh q4loop_new > /dev/null 2>&1
grep -q "build exit 0" $T/build_tree_q4loop_new.txt || { log "BUILD FAILED: q4-loop"; cut -c1-200 $T/build_tree_q4loop_new.txt | tail -20 >> $O/progress.txt; restore; exit 1; }
log "builds ok"

# the loop-on variant: the serving variant plus the two loop switches
python3 -I - "$O/q4_variant.before.json" "$T/q4_loop_variant.json" <<'PY'
import json, sys
v = json.load(open(sys.argv[1]))
v["add"] = list(v.get("add", [])) + ["--loop-adapter", "own", "--loop-passes", "2"]
json.dump(v, open(sys.argv[2], "w"), indent=1)
PY

PROMPTS='["What is 17 times 23? Reply with the number only.", "Name the capital of Australia. One word.", "Write one sentence about a river.", "List three primary colours separated by commas, nothing else."]'

ask() {   # $1 = output file: the four answers, one JSON line each, plus the usage
  python3 -I - "$1" "$PROMPTS" <<'PY'
import json, sys, urllib.request
cfg = json.load(open("/root/.claude/jobs/743230e4/tmp/qwen4_cfg.json"))
key = json.load(open("/root/.claude/jobs/743230e4/tmp/lan_server.info"))["api_key"]
prompts = json.loads(sys.argv[2])
with open(sys.argv[1], "w") as out:
    for i, p in enumerate(prompts):
        body = {"model": cfg.get("model_name", "qwen4"), "messages": [{"role": "user", "content": p}],
                "temperature": 0, "max_tokens": 3000, "stream": False}
        req = urllib.request.Request("http://127.0.0.1:8095/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", "Authorization": "Bearer " + key})
        with urllib.request.urlopen(req, timeout=900) as r:
            j = json.load(r)
        m = j["choices"][0]["message"]
        out.write(json.dumps({"id": i, "finish": j["choices"][0].get("finish_reason"), "reasoning": m.get("reasoning_content"), "content": m.get("content")}, ensure_ascii=False) + "\n")
PY
}

arm() {   # $1 = name, $2 = build tree, $3 = "off" or "on"
  local NAME=$1 TREE=$2 MODE=$3 N0 VAR=""
  bash $T/stop_8095.sh > /dev/null 2>&1
  rm -rf $PC; mkdir -p $PC                       # a fresh prompt cache for this arm
  echo '{}' > $T/q4_extra_env.json
  cp -f $O/q4_variant.before.json $T/q4_variant.json
  [ "$MODE" = on ] && VAR=$T/q4_loop_variant.json
  N0=$(wc -l < $T/lan_server.log 2>/dev/null || echo 0)
  if [ -n "$VAR" ]; then
    Q4_VARIANT=$VAR Q4_NOFLAG=1 Q4TREE=$TREE bash $T/start_8095_q4model.sh > $D/start_$NAME.txt 2>&1
  else
    Q4_NOFLAG=1 Q4TREE=$TREE bash $T/start_8095_q4model.sh > $D/start_$NAME.txt 2>&1
  fi
  if ! grep -q "^READY" $D/start_$NAME.txt; then log "arm $NAME: not ready: $(head -1 $D/start_$NAME.txt | cut -c1-120)"; return 1; fi
  log "arm $NAME: ready"
  tail -n +$((N0+1)) $T/lan_server.log | grep -a "strata generate: --loop\|loop adapter loaded\|strata loop\|refused\|error" | cut -c1-260 > $D/loopline_$NAME.txt
  ask $O/answers_$NAME.jsonl "$PROMPTS" > $D/ask_$NAME.log 2>&1 || log "arm $NAME: prompts failed"
  tail -n +$((N0+1)) $T/lan_server.log | grep -a "generated in" | grep -o "[0-9]* generated in [0-9]* ms ([0-9.]* tok/s)" > $O/speed_$NAME.txt
  log "arm $NAME: done ($(wc -l < $O/answers_$NAME.jsonl 2>/dev/null || echo 0) answers, $(wc -l < $O/speed_$NAME.txt) speed lines)"
}

arm ref_off "$REF" off
arm new_off "$L" off
arm new_on  "$L" on

{
  echo "byte-identical, main (loop off) vs q4-loop (loop off):"
  if cmp -s $O/answers_ref_off.jsonl $O/answers_new_off.jsonl; then echo "  YES"; else echo "  NO (diff follows)"; diff $O/answers_ref_off.jsonl $O/answers_new_off.jsonl | head -20; fi
  echo "speed, loop off (main, then q4-loop):"; cat $O/speed_ref_off.txt 2>/dev/null | tail -4; echo; cat $O/speed_new_off.txt 2>/dev/null | tail -4
  echo "speed, loop on (own, 2 passes):"; tail -4 $O/speed_new_on.txt 2>/dev/null
  echo "loop lines, loop on:"; cat $D/loopline_new_on.txt 2>/dev/null | head -12
  echo "answers, loop on, to read by hand: $O/answers_new_on.jsonl"
} > $O/summary.txt
log "summary written: $O/summary.txt"

restore
