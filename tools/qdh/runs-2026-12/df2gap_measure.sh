#!/bin/bash
# DFlash2 gap measurement on the df2-gap build (Strata-df2gap, opt-in depth switches). NOT RUN BY THE AGENT: the coordinator runs it.
# Same lock / restore procedure and the same 6 prompts (max 1500 tokens) as df2_measure.sh. Temperature 0 for every arm.
# Arms (each new switch alone, against the default on the same binary, plus the MTP reference):
#   mtp_t0     : serving variant (MTP head)                         -> reference
#   df2_def_t0 : --draft dflash2, defaults (the --spec-min-p gate)   -> the baseline on this binary
#   df2_minp0  : + STRATA_DF2_MINP=0 (no probability gate for DFlash2 windows)
#   df2_adapt  : + STRATA_DF2_ADAPT=1 (adaptive depth)
# Reads per request: "generated in ... drafts accepted x of y" (pooled, counts drafts after a rejection too) and the
# "draft positions (accepted/reached)" line (per position, reached = every earlier draft accepted: the honest rate).
# Output: $O/summary.txt, written by the python step at the end (per arm: tok/s, tokens per round, per-position rates).
T=/root/.claude/jobs/743230e4/tmp
O=/mnt/nvme/strata-data/qdh/df2gap_measure; D=$O/logs
NEW_TREE=/home/Projects/hotrod/Strata-df2gap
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
restore() {   # the 8095 serving config is put back with the default engine tree (Q4TREE unset)
  bash $T/stop_8095.sh > /dev/null 2>&1
  for f in $PACK_FILES; do b="$O/pack_state_before/$(echo "$f" | tr / _)"; [ -f "$b" ] && ! cmp -s "$b" "$f" && cp -p "$b" "$f" && log "put back $f"; done
  command cp -f $O/q4_variant.before.json $T/q4_variant.json
  command cp -f $O/q4_extra_env.before.json $T/q4_extra_env.json
  rm -rf $PC; [ -d $O/prompt-cache.before-check ] && mv $O/prompt-cache.before-check $PC
  env -u Q4TREE Q4_NOFLAG=1 bash <(sed '/rm -f/d' $T/start_8095_q4model.sh) 9>&- > $O/restore.txt 2>&1
  log "8095 restored: $(head -1 $O/restore.txt | cut -c1-40)"
  flock -u 9; touch $O/DONE
}
trap restore EXIT
# variants: the serving variant with --spec 6 and the DFlash2 pack, plus each arm's env (STRATA_DF2_DEBUG=1 as in df2_measure.sh)
python3 -I - "$O/q4_variant.before.json" "$T/df2gap_base.json" <<'PY'
import json, sys
v = json.load(open(sys.argv[1]))
add = list(v.get("add", []))
if "--spec" in add: i = add.index("--spec"); add[i+1] = "6"
add += ["--draft", "dflash2", "--draft-model", "/mnt/nvme/qwen4-pack/dflash2.pack"]
v["add"] = add
v.setdefault("env", {})["STRATA_DF2_DEBUG"] = "1"
json.dump(v, open(sys.argv[2], "w"), indent=1)
PY
python3 -I - "$T/df2gap_base.json" "$T/df2gap_minp0.json" "STRATA_DF2_MINP" "0" <<'PY'
import json, sys
v = json.load(open(sys.argv[1])); v["env"][sys.argv[3]] = sys.argv[4]; json.dump(v, open(sys.argv[2], "w"), indent=1)
PY
python3 -I - "$T/df2gap_base.json" "$T/df2gap_adapt.json" "STRATA_DF2_ADAPT" "1" <<'PY'
import json, sys
v = json.load(open(sys.argv[1])); v["env"][sys.argv[3]] = sys.argv[4]; json.dump(v, open(sys.argv[2], "w"), indent=1)
PY
PROMPTS='["Prove that the square root of 2 is irrational, step by step.", "Write a Python function that merges two sorted lists, with a short explanation.", "Explain how a transformer attention head works, in about 250 words.", "A train leaves at 9:15 and travels 340 km at 85 km/h. When does it arrive? Show the working.", "Write a short story (about 200 words) about a lighthouse keeper.", "List the planets of the solar system with one fact each, as a table."]'
ask() {   # $1 out file, $2 temperature (same request shape as df2_measure.sh)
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
arm() {   # name, variant file ("" = the serving variant), temperature
  local NAME=$1 VAR=$2 TEMP=$3 N0
  bash $T/stop_8095.sh > /dev/null 2>&1
  rm -rf $PC; mkdir -p $PC
  echo '{}' > $T/q4_extra_env.json
  command cp -f $O/q4_variant.before.json $T/q4_variant.json
  N0=$(wc -l < $T/lan_server.log 2>/dev/null || echo 0)
  # the new engine tree's build (Q4TREE is read by start_8095_q4model.sh; it copies the binary and libstrata_kq.so)
  if [ -n "$VAR" ]; then Q4TREE=$NEW_TREE Q4_VARIANT=$VAR Q4_NOFLAG=1 bash <(sed '/rm -f/d' $T/start_8095_q4model.sh) 9>&- > $D/start_$NAME.txt 2>&1
  else Q4TREE=$NEW_TREE Q4_NOFLAG=1 bash <(sed '/rm -f/d' $T/start_8095_q4model.sh) 9>&- > $D/start_$NAME.txt 2>&1; fi
  grep -q "^READY" $D/start_$NAME.txt || { log "arm $NAME: not ready: $(head -1 $D/start_$NAME.txt | cut -c1-140)"; return 1; }
  log "arm $NAME: ready"
  ask $O/answers_$NAME.jsonl $TEMP > $D/ask_$NAME.log 2>&1 || log "arm $NAME: prompts failed ($(tail -1 $D/ask_$NAME.log | cut -c1-100))"
  tail -n +$((N0+1)) $T/lan_server.log | grep -a "generated in" | grep -o "[0-9]* generated in [0-9]* ms ([0-9.]* tok/s), drafts accepted [0-9]* of [0-9]*" > $O/speed_$NAME.txt
  tail -n +$((N0+1)) $T/lan_server.log | grep -a "draft positions (accepted/reached)" | cut -c1-400 > $O/positions_$NAME.txt
  tail -n +$((N0+1)) $T/lan_server.log | grep -a "generated in\|DFlash2 drafter on\|dflash2 debug: round" | cut -c1-260 > $O/dflashlines_$NAME.txt
  log "arm $NAME: done ($(wc -l < $O/answers_$NAME.jsonl 2>/dev/null) answers)"
}
arm mtp_t0 "" 0
arm df2_def_t0 $T/df2gap_base.json 0
arm df2_minp0 $T/df2gap_minp0.json 0
arm df2_adapt $T/df2gap_adapt.json 0
python3 -I - "$O" > $O/summary.txt <<'PY'
import re, sys, os
O = sys.argv[1]
for name in ["mtp_t0", "df2_def_t0", "df2_minp0", "df2_adapt"]:
    sp = os.path.join(O, "speed_%s.txt" % name); ps = os.path.join(O, "positions_%s.txt" % name)
    if not os.path.exists(sp): print("== %s: missing" % name); continue
    gen = acc = off = 0; tps = []
    for ln in open(sp):
        m = re.search(r"(\d+) generated in \d+ ms \(([\d.]+) tok/s\), drafts accepted (\d+) of (\d+)", ln)
        if m:
            g, t, a, d = int(m.group(1)), float(m.group(2)), int(m.group(3)), int(m.group(4))
            gen += g; acc += a; off += d; tps.append(t)
    acc_by = {}; rch_by = {}
    if os.path.exists(ps):
        for ln in open(ps):
            for j, a, r in re.findall(r"(\d+) (\d+)/(\d+) \(", ln):
                acc_by[int(j)] = acc_by.get(int(j), 0) + int(a); rch_by[int(j)] = rch_by.get(int(j), 0) + int(r)
    rounds = gen - acc   # each round commits its accepted drafts plus one token (first windows and cold rounds included)
    tot_a = sum(acc_by.values()); tot_r = sum(rch_by.values())
    print("== %s: %d tokens, mean %.1f tok/s (requests %d)" % (name, gen, sum(tps) / max(1, len(tps)), len(tps)))
    print("   pooled drafts accepted %d of %d (%.1f%%; counts drafts after a rejection)" % (acc, off, 100.0 * acc / max(1, off)))
    print("   per reached position: " + " ".join("p%d %d/%d=%.1f%%" % (j, acc_by[j], rch_by[j], 100.0 * acc_by[j] / rch_by[j]) for j in sorted(rch_by) if rch_by[j]))
    print("   per reached, all positions: %.1f%% over %d reached drafts; tokens per round ~%.2f (%d rounds)" % (
        100.0 * tot_a / max(1, tot_r), tot_r, gen / max(1, rounds), rounds))
PY
log "summary: $O/summary.txt"
