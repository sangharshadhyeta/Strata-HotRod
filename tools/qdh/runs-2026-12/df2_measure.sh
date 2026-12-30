#!/bin/bash
# DFlash2 on Qwen4, current serving binary (main with the causal mask / prompt-tap / tap fixes). Arms (same 6 prompts, max 1500 tokens):
#   mtp_t0  : serving variant (MTP head), temperature 0      -> reference
#   df2_t0  : --draft dflash2, temperature 0                 -> the upstream-comparable regime
#   df2_t1  : --draft dflash2, temperature 1.0 (model card)  -> what serve requests get by default
# Reads "generated in ... drafts accepted x of y" per request and the STRATA_DF2_DEBUG lines. Takes the 8095 lock, restores serving.
T=/root/.claude/jobs/743230e4/tmp
O=/mnt/nvme/strata-data/qdh/df2_measure; D=$O/logs
PC=/mnt/nvme/qwen4-rco-pack/prompt-cache
mkdir -p $O $D; : > $O/progress.txt
log() { echo "$(date +%H:%M:%S) $*" >> $O/progress.txt; }
exec 9> $T/8095.lock; flock 9
log "lock taken"
command cp -f $T/q4_variant.json $O/q4_variant.before.json
command cp -f $T/q4_extra_env.json $O/q4_extra_env.before.json
[ -d $PC ] && mv $PC $O/prompt-cache.before-check
mkdir -p $PC
PACK_FILES="/mnt/nvme/qwen4-pack/ud-q4_k_xl/online-tune.txt /mnt/nvme/strata-data/packs/q4kxl/online-tune.txt /mnt/nvme/strata-data/packs/q4kxl/prefill-chunk.txt"
mkdir -p $O/pack_state_before
for f in $PACK_FILES; do [ -f "$f" ] && cp -p "$f" "$O/pack_state_before/$(echo "$f" | tr / _)"; done
restore() {
  bash $T/stop_8095.sh > /dev/null 2>&1
  for f in $PACK_FILES; do b="$O/pack_state_before/$(echo "$f" | tr / _)"; [ -f "$b" ] && ! cmp -s "$b" "$f" && cp -p "$b" "$f" && log "put back $f"; done
  command cp -f $O/q4_variant.before.json $T/q4_variant.json
  command cp -f $O/q4_extra_env.before.json $T/q4_extra_env.json
  rm -rf $PC; [ -d $O/prompt-cache.before-check ] && mv $O/prompt-cache.before-check $PC
  Q4_NOFLAG=1 bash <(sed '/rm -f/d' $T/start_8095_q4model.sh) 9>&- > $O/restore.txt 2>&1
  log "8095 restored: $(head -1 $O/restore.txt | cut -c1-40)"
  flock -u 9; touch $O/DONE
}
trap restore EXIT
python3 -I - "$O/q4_variant.before.json" "$T/q4_df2_variant.json" <<'PY'
import json, sys
v = json.load(open(sys.argv[1]))
add = list(v.get("add", []))
# the serving variant has "--spec 4"; DFlash2 drafts up to 7 (spec 6 as in the earlier DFlash2 serve)
if "--spec" in add: i = add.index("--spec"); add[i+1] = "6"
add += ["--draft", "dflash2", "--draft-model", "/mnt/nvme/qwen4-pack/dflash2.pack"]
v["add"] = add
v.setdefault("env", {})["STRATA_DF2_DEBUG"] = "1"
json.dump(v, open(sys.argv[2], "w"), indent=1)
PY
PROMPTS='["Prove that the square root of 2 is irrational, step by step.", "Write a Python function that merges two sorted lists, with a short explanation.", "Explain how a transformer attention head works, in about 250 words.", "A train leaves at 9:15 and travels 340 km at 85 km/h. When does it arrive? Show the working.", "Write a short story (about 200 words) about a lighthouse keeper.", "List the planets of the solar system with one fact each, as a table."]'
ask() {   # $1 out file, $2 temperature
  python3 -I - "$1" "$PROMPTS" "$2" <<'PY'
import json, sys, urllib.request
cfg = json.load(open("/root/.claude/jobs/743230e4/tmp/qwen4_cfg.json"))
key = json.load(open("/root/.claude/jobs/743230e4/tmp/lan_server.info"))["api_key"]
temp = float(sys.argv[3])
with open(sys.argv[1], "w") as out:
    for i, p in enumerate(json.loads(sys.argv[2])):
        body = {"model": cfg.get("model_name", "qwen4"), "messages": [{"role": "user", "content": p}], "temperature": temp, "max_tokens": 1500, "stream": False}
        req = urllib.request.Request("http://127.0.0.1:8095/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json", "Authorization": "Bearer " + key})
        with urllib.request.urlopen(req, timeout=1200) as r:
            j = json.load(r)
        m = j["choices"][0]["message"]
        out.write(json.dumps({"id": i, "finish": j["choices"][0].get("finish_reason"), "tokens": j.get("usage", {}).get("completion_tokens"), "content": m.get("content")}, ensure_ascii=False) + "\n")
PY
}
arm() {   # name, variant file ("" = serving variant), temperature
  local NAME=$1 VAR=$2 TEMP=$3 N0
  bash $T/stop_8095.sh > /dev/null 2>&1
  rm -rf $PC; mkdir -p $PC
  echo '{}' > $T/q4_extra_env.json
  command cp -f $O/q4_variant.before.json $T/q4_variant.json
  N0=$(wc -l < $T/lan_server.log 2>/dev/null || echo 0)
  if [ -n "$VAR" ]; then Q4_VARIANT=$VAR Q4_NOFLAG=1 bash <(sed '/rm -f/d' $T/start_8095_q4model.sh) 9>&- > $D/start_$NAME.txt 2>&1
  else Q4_NOFLAG=1 bash <(sed '/rm -f/d' $T/start_8095_q4model.sh) 9>&- > $D/start_$NAME.txt 2>&1; fi
  grep -q "^READY" $D/start_$NAME.txt || { log "arm $NAME: not ready: $(head -1 $D/start_$NAME.txt | cut -c1-140)"; return 1; }
  log "arm $NAME: ready"
  ask $O/answers_$NAME.jsonl $TEMP > $D/ask_$NAME.log 2>&1 || log "arm $NAME: prompts failed ($(tail -1 $D/ask_$NAME.log | cut -c1-100))"
  tail -n +$((N0+1)) $T/lan_server.log | grep -a "generated in" | grep -o "[0-9]* generated in [0-9]* ms ([0-9.]* tok/s), drafts accepted [0-9]* of [0-9]*" > $O/speed_$NAME.txt
  tail -n +$((N0+1)) $T/lan_server.log | grep -a -i "df2\|dflash" | cut -c1-260 > $O/df2lines_$NAME.txt
  log "arm $NAME: done ($(wc -l < $O/answers_$NAME.jsonl 2>/dev/null) answers)"
}
arm mtp_t0 "" 0
arm df2_t0 $T/q4_df2_variant.json 0
arm df2_t1 $T/q4_df2_variant.json 1.0
{ for a in mtp_t0 df2_t0 df2_t1; do echo "== $a"; cat $O/speed_$a.txt; done; } > $O/summary.txt
log "summary: $O/summary.txt"
