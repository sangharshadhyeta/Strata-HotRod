#!/bin/bash
# Student recording for the expert-train KD data: the Qwen4-35B (GSQ-RCO / UD-Q4_K_XL, as the 15 Dec grad1 recording) reads the
# same prompt+answer token ids through the prompt (prefill) path with the router trace on, so GRADL/GRADF hold layer 39.
# NOT RUN. Needs the owner's go-ahead: it stops the 8095 serving engine and restarts it at the end.
# Usage: record_student.sh <ANSWERS_DIR> <PLAN_JSON> <OUTDIR>   (the plan comes from kd_data.py plan; it caps the rows)
set -u
T=/root/.claude/jobs/743230e4/tmp
HERE=/home/Projects/hotrod/Strata-expert-train/tools/expert_train/kd
A=${1:?answers dir}; PLAN=${2:?plan json}; O=${3:?outdir}
[ -e "$O/student.rtr2" ] && { echo "refusing: $O/student.rtr2 exists"; exit 1; }
mkdir -p "$O"; P=$O/progress.txt; : > "$P"
# the trace is about 254 KB per prompt row (measured on grad1); the plan's est_bytes must stay under 3 GB
EST=$(/usr/bin/python3 -c "import json;print(json.load(open('$PLAN'))['est_bytes'])")
[ "$EST" -gt 2800000000 ] && { echo "plan estimates $EST bytes: over the 2.8 GB cap, lower --budget-rows" >> "$P"; exit 1; }
FREE=$(df -BG --output=avail /mnt/nvme | tail -1 | tr -dc 0-9); [ "${FREE:-0}" -lt 4 ] && { echo "less than 4 GB free" >> "$P"; exit 1; }
# the config copy: the learned-profile save goes to this output folder, not to the live learned folder
CFG=$O/student_cfg.json
/usr/bin/python3 -c "
import json
c = json.load(open('/mnt/nvme/strata-data/qdh/router/grad1/grad_cfg.json'))
a = c['args']
if '--expert-profile-save' in a:
    k = a.index('--expert-profile-save'); del a[k:k+2]
c['args'] = a
json.dump(c, open('$CFG', 'w'), indent=1)
"
exec 9> $T/8095.lock; flock 9
echo "lock taken $(date +%T)" >> "$P"
bash $T/stop_8095.sh > /dev/null 2>&1
WRAP="systemd-run --scope -q -p MemoryMax=29G -p MemorySwapMax=0"
cd "$HERE"
$WRAP env CUDA_VISIBLE_DEVICES= /usr/bin/python3 kd_data.py record --config $CFG --answers $A --plan $PLAN --out $O > $O/record.log 2>&1
echo "record exit $?" >> "$P"
bash $T/start_8095_q4model.sh > $O/restore.txt 2>&1
echo "8095 restored: $(head -1 $O/restore.txt | cut -c1-30) $(date +%T)" >> "$P"
flock -u 9
echo DONE >> "$P"
