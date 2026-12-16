#!/bin/bash
# Student recording for the expert-train KD data: the Qwen4-35B (UD-Q4_K_XL, as the 15 Dec grad1 recording) reads the same
# prompt+answer token ids through the prompt (prefill) path with the router trace on, batch by batch. Each batch's raw trace
# (all layers' prefill x plus the last-layer GRAD records, about 254 KB per prompt row) is filtered to layer 39 at extraction
# (X, R, inj, tok, ids, pos) and deleted only after every prompt of that batch is extracted and checked. Peak new disk:
# the kept rows (about 2.1 GB for 300 prompts at 64 answer tokens) plus one raw batch (about 0.55 GB at 12 prompts per batch): worst case about 2.8 GB.
# NOT RUN. Needs the owner's go-ahead: it stops the 8095 serving engine and restarts it at the end.
# Usage: record_student.sh <ANSWERS_DIR> <PLAN_JSON> <OUTDIR>
set -u
T=/root/.claude/jobs/743230e4/tmp
HERE=/home/Projects/hotrod/Strata-expert-train/tools/expert_train/kd
A=${1:?answers dir}; PLAN=${2:?plan json}; O=${3:?outdir}
[ -e "$O/student" ] && { echo "refusing: $O/student exists"; exit 1; }
mkdir -p "$O/student" "$O/raw"; P=$O/progress.txt; : > "$P"
NB=$(/usr/bin/python3 -c "import json;print(len(json.load(open('$PLAN'))['batches']))")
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
for ((b=0; b<NB; b++)); do
  TR=$O/raw/batch_$b.rtr2
  $WRAP env CUDA_VISIBLE_DEVICES= /usr/bin/python3 kd_data.py record --config $CFG --answers $A --plan $PLAN --batch $b --trace $TR >> $O/record.log 2>&1 \
    || { echo "record batch $b FAILED (trace kept at $TR)" >> "$P"; break; }
  CUDA_VISIBLE_DEVICES= /usr/bin/python3 kd_data.py extract --answers $A --plan $PLAN --batch $b --trace $TR --out $O/student \
    --delete-trace >> $O/extract.log 2>&1 \
    || { echo "extract batch $b FAILED (trace kept at $TR)" >> "$P"; break; }
  echo "batch $b done $(date +%T)" >> "$P"
done
bash $T/start_8095_q4model.sh > $O/restore.txt 2>&1
echo "8095 restored: $(head -1 $O/restore.txt | cut -c1-30) $(date +%T)" >> "$P"
flock -u 9
echo DONE >> "$P"
