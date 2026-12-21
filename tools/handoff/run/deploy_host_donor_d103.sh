#!/bin/bash
# host (already restarting from wt_all) -> donor -> WAIT for the user's go (file go_d103) -> d103 step request through 8095
T=/root/.claude/jobs/743230e4/tmp; D=$T/duo; S2=$T/seq_step2
timeout 900 bash -c 'until curl -s -m 3 http://127.0.0.1:8095/health | grep -q qwen4; do sleep 5; done'
echo "$(date +%T) HOST_UP (page from wt_all)" >> $S2/steps.log
if ! curl -s -m 3 http://127.0.0.1:8102/health | grep -q "deepseek-v4.1-flash"; then
  bash $D/seq_donor_start.sh > $S2/donor_start.out 2>&1
  timeout 1800 bash -c 'until curl -s -m 3 http://127.0.0.1:8102/health | grep -q "deepseek-v4.1-flash"; do sleep 5; done'
fi
echo "$(date +%T) DONOR_UP - waiting for the go file" >> $S2/steps.log
until [ -f $S2/go_d103 ]; do sleep 2; done
echo "$(date +%T) GO received: starting d103" >> $S2/steps.log
cd $S2 && timeout 3600 python3 -I legs_d103.py 2 > $S2/legs.out 2>&1
echo "$(date +%T) D103_DONE rc=$?" >> $S2/steps.log
echo DEPLOY_FINISHED >> $S2/steps.log
