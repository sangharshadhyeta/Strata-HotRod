#!/bin/bash
# LoRA with the REAL adapter AtomicChat/Qwen4-35B-A3B-Pi-LoRA (rank 8, alpha 16, layer 39 q_proj and v_proj only), downloaded to /mnt/nvme/lora-real/pi.
#  1. exact scorer arms on the Unsloth 35B (5 texts): R_peft (--lora folder) and R_gguf (--lora adapter.gguf) -> must be byte-identical to each other;
#     both compared with the no-adapter run of test 1 (the effect of one layer's q/v)
#  2. serve arms (chat, temperature 0, 4 coding prompts): G_base and G_pi -> answers read by hand, speed
T=/root/.claude/jobs/743230e4/tmp
O=/mnt/nvme/strata-data/qdh/lora_test8; mkdir -p $O/arms; LOG=$O/progress.txt; : > $LOG
LB=/home/Projects/hotrod/Strata-lora/build-cuda
Q=/home/Projects/hotrod/Strata-q4/tools/quant_quality.py
IDS=/home/Projects/hotrod/Strata-q4/data/quant_quality/v1/set.ids.json
SRC_CFG=/mnt/nvme/strata-data/qdh/l0_select/cfg.json
PI=/mnt/nvme/lora-real/pi
PC=/mnt/nvme/qwen4-rco-pack/prompt-cache
TUNE=/mnt/nvme/qwen4-pack/ud-q4_k_xl/online-tune.txt
WRAP="systemd-run --scope -q -p MemoryMax=29G -p MemorySwapMax=0"
say() { echo "$(date +%H:%M:%S) $*" | tee -a $LOG; }
[ -d "$O" ] && [ -d "$PI" ] && [ -f "$T/8095.lock" ] || { echo "paths missing"; exit 1; }
exec 9> $T/8095.lock; flock 9
PACK_FILES="/mnt/nvme/qwen4-pack/ud-q4_k_xl/online-tune.txt /mnt/nvme/strata-data/packs/q4kxl/online-tune.txt /mnt/nvme/strata-data/packs/q4kxl/prefill-chunk.txt"
mkdir -p $O/pack_state_before
for f in $PACK_FILES; do [ -f "$f" ] && cp -p "$f" "$O/pack_state_before/$(echo "$f" | tr / _)"; done
command cp -f $T/q4_variant.json $O/q4_variant.before.json
command cp -f $T/q4_extra_env.json $O/q4_extra_env.before.json
[ -s $O/q4_variant.before.json ] || { echo "no variant copy"; exit 1; }
restored=0
restore() {
  [ $restored = 1 ] && return; restored=1
  for f in $PACK_FILES; do b="$O/pack_state_before/$(echo "$f" | tr / _)"; [ -f "$b" ] && ! cmp -s "$b" "$f" && cp -p "$b" "$f" && say "put back $f"; done
  command cp -f $O/q4_variant.before.json $T/q4_variant.json
  command cp -f $O/q4_extra_env.before.json $T/q4_extra_env.json
  [ -d $O/prompt-cache.G_base ] && { rm -rf $PC; mv $O/prompt-cache.G_base $PC; }
  Q4_NOFLAG=1 bash <(sed '/rm -f/d' $T/start_8095_q4model.sh) 9>&- > $O/restore.txt 2>&1
  say "8095 restored: $(head -1 $O/restore.txt | cut -c1-30)"; flock -u 9; touch $O/DONE
}
trap restore EXIT
say "stopping 8095"; bash $T/stop_8095.sh > /dev/null 2>&1

mkcfg() {   # name, extra args...
  local N=$1; shift
  python3 -I - "$SRC_CFG" "$O/arms/$N.cfg.json" "$LB" "$@" <<'PYEOF'
import json, sys
c = json.load(open(sys.argv[1])); B = sys.argv[3]
c["exe"] = B + "/strata"; c["lib_dirs"] = [B]
c["args"] = c["args"] + sys.argv[4:]
json.dump(c, open(sys.argv[2], "w"), indent=1)
PYEOF
}
run_arm() {   # name, extra args...
  local N=$1; mkdir -p $O/arms/$N; mkcfg "$@"
  for w in $(seq 1 24); do [ $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) -ge 20 ] && break; sleep 5; done
  t0=$(date +%s)
  python3 $Q run --config $O/arms/$N.cfg.json --ids $IDS --out $O/arms/$N/run.tsv --wrap "$WRAP" > $O/arms/$N/scorer.log 2>&1
  say "arm $N rc=$? ($(( $(date +%s) - t0 )) s)"
}


PROMPTS='["Write a bash one-liner that lists the five largest files under the current directory.", "Write a Python function that parses an ISO date string and returns the weekday name.", "What does `git rebase -i HEAD~3` do? Answer in three sentences.", "Fix this code: for i in range(10) print(i)"]'
python3 -I - $O/q4_variant.before.json $T/q4_pi_variant.json <<'PYEOF'
import json, sys
v = json.load(open(sys.argv[1])); v["add"] = list(v.get("add", [])) + ["--lora", "/mnt/nvme/lora-real/pi"]
json.dump(v, open(sys.argv[2], "w"), indent=1)
PYEOF
serve_arm() {   # name, variant file or ""
  local NAME=$1 VAR=$2 N0
  bash $T/stop_8095.sh > /dev/null 2>&1
  [ -d $PC ] && mv $PC $O/prompt-cache.$NAME
  mkdir -p $PC
  echo '{}' > $T/q4_extra_env.json
  command cp -f $O/q4_variant.before.json $T/q4_variant.json
  N0=$(wc -l < $T/lan_server.log 2>/dev/null || echo 0)
  if [ -n "$VAR" ]; then Q4TREE=/home/Projects/hotrod/Strata-lora Q4_VARIANT=$VAR Q4_NOFLAG=1 bash <(sed '/rm -f/d' $T/start_8095_q4model.sh) 9>&- > $O/start_$NAME.txt 2>&1
  else Q4TREE=/home/Projects/hotrod/Strata-lora Q4_NOFLAG=1 bash <(sed '/rm -f/d' $T/start_8095_q4model.sh) 9>&- > $O/start_$NAME.txt 2>&1; fi
  grep -q "^READY" $O/start_$NAME.txt || { say "serve arm $NAME not ready"; return 1; }
  python3 -I $T/lora_ask.py $O/answers_$NAME.jsonl "$PROMPTS" > $O/ask_$NAME.log 2>&1
  tail -n +$((N0+1)) $T/lan_server.log | grep -a "generated in" | grep -o "[0-9]* generated in [0-9]* ms ([0-9.]* tok/s), drafts accepted [0-9]* of [0-9]*" > $O/speed_$NAME.txt
  tail -n +$((N0+1)) $T/lan_server.log | grep -a "lora" | cut -c1-200 > $O/loralines_$NAME.txt
  say "serve arm $NAME done"
}
python3 -I - $O/q4_variant.before.json $T/q4_loop_variant.json <<'EOF_V'
import json, sys
v = json.load(open(sys.argv[1])); v["add"] = list(v.get("add", [])) + ["--loop-adapter", "own", "--loop-passes", "2"]
json.dump(v, open(sys.argv[2], "w"), indent=1)
EOF_V
serve_arm G_base ""
serve_arm G_pi $T/q4_pi_variant.json
serve_arm G_loop $T/q4_loop_variant.json
say "all arms done"
