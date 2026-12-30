#!/bin/bash
# the oracle test: stops 8095 (authorised: "use 8095 as you like"), runs the driver, restores 8095
T=/root/.claude/jobs/743230e4/tmp; O=$T/oracle_out3; mkdir -p $O
exec 9> $T/8095.lock; flock 9
restored=0
restore() { [ $restored = 1 ] && return; restored=1
  Q4_NOFLAG=1 bash $T/start_8095_q4model.sh 9>&- > $O/restore.txt 2>&1
  echo "$(date +%H:%M:%S) 8095 restored: $(head -1 $O/restore.txt | cut -c1-40)" >> $O/progress.txt; flock -u 9; touch $O/DONE; }
trap restore EXIT
echo "$(date +%H:%M:%S) stopping 8095" > $O/progress.txt
bash $T/stop_8095.sh > /dev/null 2>&1
python3 $T/oracle_driver3.py $O --budget-min ${BUDGET_MIN:-35} --lambda ${LAMBDA:-8} --init /home/Projects/serving/ple-patch/on.strplep > $O/driver.out 2>&1
echo "$(date +%H:%M:%S) driver exit $?" >> $O/progress.txt
