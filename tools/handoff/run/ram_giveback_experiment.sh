#!/bin/bash
# ONE clean experiment: host WITH --resident-budget-gib auto (fresh) -> Qwen warm speed -> RAM give-back -> donor on the freed RAM -> donor speed x3 -> stop donor -> RAM release -> Qwen speed after -> restore the previous host.
T=/root/.claude/jobs/743230e4/tmp; X=$T/ram_exp; ASK="python3 -I $T/ram_session/ask.py"
KEY=$(python3 -c "import json;print(json.load(open('$T/lan_server.info'))['api_key'])")
exec 9> $T/8095.lock; flock 9
say(){ echo "$(date +%T) $*" | tee -a $X/log.txt; }
qwen_speed(){ for i in 1 2 3; do $ASK 8095 q 0 450 $T/lan_server.log "Write about the sea in a flowing paragraph of around 300 words." 2>&1 | grep -E "^ENGINE" | sed 's/.*prompt/prompt/' | cut -c1-200 | while read l; do say "QWEN[$1] $l"; done; done; }
exact(){ for q in "What is 17 times 23? Answer with the number only.:391" "Name the capital of Australia in one word.:Canberra" "Compute 2^20. Answer with just the number.:1048576" "How many letters r are in the word strawberry? Answer with just the number.:3"; do p="${q%:*}"; w="${q##*:}"; a=$(curl -s -m 60 -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" -d "{\"model\":\"q\",\"temperature\":0,\"max_tokens\":300,\"messages\":[{\"role\":\"user\",\"content\":\"$p\"}]}" http://127.0.0.1:8095/v1/chat/completions | python3 -c "import json,sys;d=json.load(sys.stdin);print(d['choices'][0]['message'].get('content') or '')"); case "$a" in *$w*) say "EXACT[$1] ok $w";; *) say "EXACT[$1] WRONG want $w got ${a:0:40}";; esac; done; }
memline(){ say "MEM[$1] $(free -m | sed -n 2p | tr -s ' ') | gpu $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"; }
say "=== stop donor+host, restart host WITH the flag"
DP=$(pgrep -f "Strata-ds/serve/server.py --engine strata --port 8102" | head -1); [ -n "$DP" ] && kill $DP $(pgrep -P $DP) 2>/dev/null
bash $T/stop_8095.sh > $X/stop.out 2>&1
bash $T/seq_step/host_start_resident.sh > $X/host_start.out 2>&1
timeout 600 bash -c 'until curl -s -m 3 http://127.0.0.1:8095/health | grep -q qwen4; do sleep 3; done'
say "host up: $(grep -a 'engine started' $T/lan_server.log | tail -1 | grep -o -E 'resident-budget-gib [a-z0-9]*|expert-cache [0-9a-z]*' | tr '\n' ' ')"
sleep 5; memline "host fresh (flag)"
qwen_speed "flag, before give-back"; exact "flag, before give-back"
HP=$(pgrep -f "strata_q4model_.*--serve" | head -1)
say "host RSS before give-back: $(awk '/VmRSS|RssAnon/{printf "%s %s kB ",$1,$2}' /proc/$HP/status)"
TOT=$(awk '/MemTotal/{print int($2/1024)}' /proc/meminfo)
say "GIVE-BACK: $(curl -s -m 300 -X POST -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' -d "{\"reserve_mib\": $TOT}" http://127.0.0.1:8095/v1/ram | cut -c1-200)"
sleep 3; say "host RSS after give-back: $(awk '/VmRSS|RssAnon/{printf "%s %s kB ",$1,$2}' /proc/$HP/status)"; memline "after give-back"
say "=== start donor (computed cap)"
bash $T/ram_session/donor_start_computed_cap.sh > $X/donor_start.out 2>&1
timeout 600 bash -c 'until curl -s -m 3 http://127.0.0.1:8102/health | grep -q "deepseek-v4.1-flash"; do sleep 3; done'
say "donor store: $(grep -a -E 'RAM store: up to|RAM store: [0-9]+ of the profile' $T/seq_real/donor_server.log | tail -2 | cut -c1-160 | tr '\n' '|')"
say "donor VRAM: $(grep -a -E 'CUDA0 layers' $T/seq_real/donor_server.log | tail -1 | cut -c1-200)"; memline "donor up"
for i in 1 2 3; do $ASK 8102 deepseek-v4.1-flash 0.6 300 $T/seq_real/donor_server.log "Write a practical guide of at least 300 words for a walk in Lisbon." 2>&1 | head -3 | cut -c1-260 | while read l; do say "DONOR[$i] $l"; done; grep -a -E "STAT tok_s" $T/seq_real/donor_server.log | tail -1 | cut -c1-200 | while read l; do say "DONORSTAT[$i] $l"; done; done
memline "after donor runs"
say "=== stop donor, release Qwen RAM"
DP=$(pgrep -f "Strata-ds/serve/server.py --engine strata --port 8102" | head -1); kill $DP $(pgrep -P $DP) 2>/dev/null; sleep 10
say "RELEASE: $(curl -s -m 300 -X POST -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' -d '{"release": true}' http://127.0.0.1:8095/v1/ram | cut -c1-200)"
sleep 5; memline "after release"
qwen_speed "flag, right after release"; exact "flag, after release"
say "=== restore the previous host"
bash $T/stop_8095.sh > $X/stop2.out 2>&1
bash $T/seq_step/host_start.sh > $X/host_start2.out 2>&1
timeout 600 bash -c 'until curl -s -m 3 http://127.0.0.1:8095/health | grep -q qwen4; do sleep 3; done'
sleep 5; say "host restored: $(grep -a 'engine started' $T/lan_server.log | tail -1 | grep -o -E 'resident-budget-gib [a-z0-9]*|expert-cache [0-9a-z]*' | tr '\n' ' ')"
qwen_speed "previous config, restored"; exact "restored"; memline "final"
echo EXP_FINISHED >> $X/log.txt
