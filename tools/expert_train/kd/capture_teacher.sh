#!/bin/bash
# Teacher capture for the expert-train KD data (DistillKit-style: teacher top-k at each token of the teacher's own answers).
# NOT RUN. Needs the owner's go-ahead: it stops the 8095 serving engine (the user's server) and restarts it at the end.
# Steps: (1) build the prompt set (already in prompts_v1.jsonl); (2) teacher answers, GEN <max_new> <ids> over the chat prompts;
# (3) teacher-forced dump of prompt+answer with STRATA_LOGPOS / STRATA_LOGPOS_TOPK=64 (kd_data.py dump); (4) convert to kdtrain-v1.
# Usage: capture_teacher.sh <OUTDIR>  (OUTDIR new or empty; nothing in it is overwritten)
set -u
T=/root/.claude/jobs/743230e4/tmp                      # 8095 scripts (stop_8095.sh, start_8095_q4model.sh) and 8095.lock
HERE=/home/Projects/hotrod/Strata-expert-train/tools/expert_train/kd
CFG=$T/ours_qwen_audit_cfg.json                         # teacher: Qwen3.8 Flash-Next UD-Q4_K_XL (pack /mnt/nvme/strata-data/packs/q4kxl)
TEACHER_GGUF=/mnt/nvme/models/qwen38-flash-next-unsloth-v31/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf
O=${1:?usage: capture_teacher.sh OUTDIR}
[ -e "$O/answers/answers.jsonl" ] && { echo "refusing: $O/answers exists"; exit 1; }
mkdir -p "$O"; P=$O/progress.txt; : > "$P"
# disk: the dump is ~ 60k rows x (64 id:logp pairs) ~ 80 MB; keep the new folder under 3 GB
FREE=$(df -BG --output=avail /mnt/nvme | tail -1 | tr -dc 0-9); [ "${FREE:-0}" -lt 4 ] && { echo "less than 4 GB free on /mnt/nvme" >> "$P"; exit 1; }
exec 9> $T/8095.lock; flock 9                           # the same lock the 8095 jobs take: one engine at a time
echo "lock taken $(date +%T)" >> "$P"
bash $T/stop_8095.sh > /dev/null 2>&1
WRAP="systemd-run --scope -q -p MemoryMax=29G -p MemorySwapMax=0"
cd "$HERE"
CUDA_VISIBLE_DEVICES= /usr/bin/python3 kd_data.py tokcheck --teacher $TEACHER_GGUF \
   --student /home/Projects/models/qwen4-35b-a3b-unsloth-v31/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
   --prompts prompts_v1.jsonl >> "$P" 2>&1 || { echo "TOKENIZER MISMATCH: stop" >> "$P"; bash $T/start_8095_q4model.sh > $O/restore.txt 2>&1; flock -u 9; exit 1; }
# the answers and the dump run one engine each; kd_data starts the engine itself (through the wrap below)
$WRAP env CUDA_VISIBLE_DEVICES= /usr/bin/python3 kd_data.py answers --config $CFG --tokenizer $TEACHER_GGUF \
   --prompts prompts_v1.jsonl --out $O/answers --max-new 160 > $O/answers.log 2>&1; echo "answers exit $?" >> "$P"
$WRAP env CUDA_VISIBLE_DEVICES= /usr/bin/python3 kd_data.py dump --config $CFG --answers $O/answers --out $O/dump > $O/dump.log 2>&1; echo "dump exit $?" >> "$P"
CUDA_VISIBLE_DEVICES= /usr/bin/python3 kd_data.py convert --answers $O/answers --dump $O/dump --out $O/kdtrain > $O/convert.log 2>&1; echo "convert exit $?" >> "$P"
# restore the serving engine (same as gate_check2.sh)
bash $T/start_8095_q4model.sh > $O/restore.txt 2>&1
echo "8095 restored: $(head -1 $O/restore.txt | cut -c1-30) $(date +%T)" >> "$P"
flock -u 9
echo DONE >> "$P"
